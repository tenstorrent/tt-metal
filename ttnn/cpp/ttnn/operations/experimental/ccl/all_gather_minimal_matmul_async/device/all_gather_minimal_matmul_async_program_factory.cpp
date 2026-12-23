// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_minimal_matmul_async_device_operation.hpp"
#include "all_gather_minimal_matmul_async_program_factory.hpp"
#include <fmt/format.h>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using tt::tt_metal::DataflowBufferSpec;
using tt::tt_metal::DataMovementHardwareConfig;
using tt::tt_metal::DFBBinding;
using tt::tt_metal::DFBEndpointType;
using tt::tt_metal::DFBSpecName;
using tt::tt_metal::GlobalSemaphoreBinding;
using tt::tt_metal::GlobalSemaphoreParameter;
using tt::tt_metal::GlobalSemaphoreParamName;
using tt::tt_metal::Group;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::SemaphoreBinding;
using tt::tt_metal::SemaphoreSpec;
using tt::tt_metal::SemaphoreSpecName;
using tt::tt_metal::TensorBinding;
using tt::tt_metal::TensorParameter;
using tt::tt_metal::TensorParamName;
using tt::tt_metal::WorkUnitSpec;
using tt::tt_metal::experimental::FabricMuxBinding;
using tt::tt_metal::experimental::FabricMuxSpec;
using tt::tt_metal::experimental::FabricMuxSpecName;
using tt::tt_metal::experimental::FabricMuxSpecV1Config;
using tt::tt_metal::experimental::KernelAdvancedOptions;
using ttnn::experimental::prim::AllGatherMinimalMatmulAsyncInputs;
using ttnn::experimental::prim::AllGatherMinimalMatmulAsyncParams;

// The in1 injector reads a column chunk under one NoC transaction id; keep a chunk's reads within the
// (NOC_MAX_TRANSACTION_ID_COUNT + 1) / 2 outstanding reads per id that the NoC API allows.
constexpr uint32_t kMaxReadsPerTransactionId = 128;
// A block goes in at most this many in1 chunks: each later chunk has its own multicast pipe.
constexpr uint32_t kMaxIn1Chunks = 3;

// Spec names double as the kernels' accessor names.
const DFBSpecName DFB_IN0{"in0"};
const DFBSpecName DFB_IN1{"in1"};
const DFBSpecName DFB_OUT{"out"};
const DFBSpecName DFB_INTERMEDIATE{"intermediate"};
const DFBSpecName DFB_IN2{"in2"};
const DFBSpecName DFB_TERNARY_A{"ternary_a"};
const DFBSpecName DFB_TERNARY_B{"ternary_b"};

const TensorParamName TP_IN0{"in0"};  // the all-gather output
const TensorParamName TP_IN1{"in1"};  // the weight, or with FSDP the persistent weight buffer
const TensorParamName TP_IN2{"in2"};  // the bias
const TensorParamName TP_IN3{"in3"};  // the input: this device's shard
const TensorParamName TP_LOCAL_WEIGHT{"local_weight"};
const TensorParamName TP_TERNARY_A{"ternary_a"};
const TensorParamName TP_TERNARY_B{"ternary_b"};
TensorParamName output_param(size_t chunk) { return TensorParamName{fmt::format("out{}", chunk)}; }

const GlobalSemaphoreParamName GS_OUT_READY_BACKWARD{"out_ready_backward"};
const GlobalSemaphoreParamName GS_OUT_READY_FORWARD{"out_ready_forward"};
const GlobalSemaphoreParamName GS_BARRIER{"barrier"};
const GlobalSemaphoreParamName GS_FSDP_BACKWARD{"fsdp_backward"};
const GlobalSemaphoreParamName GS_FSDP_FORWARD{"fsdp_forward"};

const KernelSpecName K_COMPUTE{"compute"};

// A [..., 1, N] gate is broadcast from tile row 0 (validate_rows admits it only with every upper dim 1); a full
// gate of up to 32 rows also folds to one tile row, so the flag comes from the logical rows, not the folded count.
uint32_t broadcast_ternary_b_flag(const ttnn::Tensor& ternary_b) {
    return ternary_b.logical_shape()[-2] == 1 ? 1u : 0u;
}

// Which variant of the in0 and of the in1 kernel each core runs. The clients of a mux are the cores of one kernel, so
// the fabric senders of each (link, direction) are a variant of their own.
struct DmPlacement {
    static constexpr uint32_t kInjector = 0;
    static constexpr uint32_t kReceiver = 1;
    static constexpr uint32_t kFirstMux = 2;  // in0: + 2 * link + dir; in1: + link

    tt::tt_metal::CoreCoord grid;
    bool transposed = false;
    tt::tt_metal::NOC in0_noc = tt::tt_metal::NOC::NOC_0;
    tt::tt_metal::NOC in1_noc = tt::tt_metal::NOC::NOC_0;
    uint32_t num_workers_per_link = 0;
    // Directions this rank's in0 blocks (or, on Fabric2D Linear, its entry announcement) go: to the next rank, to the
    // previous one. A Linear 1D rank uses one: the previous rank, or from rank 0 the long way to the last one.
    std::array<bool, 2> in0_mux_dirs{};
    bool fsdp = false;

    uint32_t in0_chain_len() const { return transposed ? grid.y : grid.x; }
    uint32_t in1_chain_len() const { return transposed ? grid.x : grid.y; }
    uint32_t in0_idx(const tt::tt_metal::CoreCoord& core) const { return transposed ? core.x : core.y; }
    uint32_t in1_idx(const tt::tt_metal::CoreCoord& core) const { return transposed ? core.y : core.x; }

    uint32_t in0_variant(const tt::tt_metal::CoreCoord& core) const {
        const uint32_t coord = in1_idx(core);
        if (coord == 0) {
            return kInjector;
        }
        // The fabric senders sit beside the mux, at the in0 chain's high-coordinate end.
        for (const uint32_t dir : {0u, 1u}) {
            if (in0_mux_dirs[dir] && coord == in0_chain_len() - 2 + dir) {
                return kFirstMux + (2 * (in0_idx(core) / num_workers_per_link)) + dir;
            }
        }
        return kReceiver;
    }

    // FSDP: every core of a chain holds the same in1 blocks, so the one in its mux's column relays them (on the
    // untransposed grid the chain runs along the column: its high-coordinate end).
    uint32_t in1_variant(const tt::tt_metal::CoreCoord& core) const {
        const uint32_t coord = in0_idx(core);
        const uint32_t link = in1_idx(core) / num_workers_per_link;
        if (fsdp && coord == (transposed ? num_workers_per_link * link : in1_chain_len() - 1)) {
            return kFirstMux + link;
        }
        return coord == 0 ? kInjector : kReceiver;
    }
};

// A cache hit builds these names for every program: they are short enough not to allocate.
KernelSpecName in0_kernel_name(uint32_t variant) {
    if (variant < DmPlacement::kFirstMux) {
        return KernelSpecName{variant == DmPlacement::kInjector ? "in0_sender" : "in0_receiver"};
    }
    const uint32_t mux = variant - DmPlacement::kFirstMux;  // 2 * link + dir
    return KernelSpecName{fmt::format("in0_mux_{}_{}", mux / 2, mux % 2)};
}

KernelSpecName in1_kernel_name(uint32_t variant) {
    if (variant < DmPlacement::kFirstMux) {
        return KernelSpecName{variant == DmPlacement::kInjector ? "in1_sender" : "in1_receiver"};
    }
    return KernelSpecName{fmt::format("in1_mux_{}", variant - DmPlacement::kFirstMux)};
}

// The kernels a program has: the variants with a core.
struct DmKernels {
    std::vector<uint32_t> in0_variants;
    std::vector<uint32_t> in1_variants;
    std::vector<KernelSpecName> in0;
    std::vector<KernelSpecName> in1;
};

DmKernels dm_kernels(const DmPlacement& placement) {
    uint64_t in0_used = 0;
    uint64_t in1_used = 0;
    for (size_t x = 0; x < placement.grid.x; ++x) {
        for (size_t y = 0; y < placement.grid.y; ++y) {
            in0_used |= uint64_t{1} << placement.in0_variant({x, y});
            in1_used |= uint64_t{1} << placement.in1_variant({x, y});
        }
    }
    DmKernels kernels;
    kernels.in0_variants.reserve(std::popcount(in0_used));
    kernels.in0.reserve(std::popcount(in0_used));
    kernels.in1_variants.reserve(std::popcount(in1_used));
    kernels.in1.reserve(std::popcount(in1_used));
    for (; in0_used != 0; in0_used &= in0_used - 1) {
        kernels.in0_variants.push_back(std::countr_zero(in0_used));
        kernels.in0.push_back(in0_kernel_name(kernels.in0_variants.back()));
    }
    for (; in1_used != 0; in1_used &= in1_used - 1) {
        kernels.in1_variants.push_back(std::countr_zero(in1_used));
        kernels.in1.push_back(in1_kernel_name(kernels.in1_variants.back()));
    }
    return kernels;
}

DmPlacement dm_placement(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const AllGatherMinimalMatmulAsyncInputs& tensor_args,
    const ttnn::MeshCoordinate& coord) {
    const auto& act_tensor = tensor_args.input_tensor;
    const auto& device = *act_tensor.device();
    const bool fabric_2d = tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(device));
    const bool transposed = ttnn::experimental::prim::resolve_transpose_core_grid(
        attributes,
        ttnn::experimental::prim::agmm_m(attributes, act_tensor),
        ttnn::experimental::prim::agmm_n(attributes, tensor_args.weight_tensor),
        fabric_2d);

    /**
     * We originally saw that for non-square outputs, N > M was significantly faster than M > N.
     * This is because originally, the in0 DM kernel was responsible for reading in0 and writing output.
     * When M > N, the in0 DM kernel has more data to read on top of its responsibility to write output.
     *
     * An optimization is to have the DM kernel with less data to read handle writes, and transpose the core_grid
     * to keep NOC usage consistent. With this optimization, N > M performance is symmetric with M > N.
     *
     * The smaller input read and mcast is always across a row of cores (x, y): (0, core_y) -> (grid_size.x-1, core_y)
     * The larger input read and mcast is always across a column of cores (x, y): (core_x, 0) -> (core_x. grid_size.y-1)
     *
     * Output is always written by DM reading the smaller input.
     *
     * The DM kernel that writes the output runs on RISCV_0, the other one on RISCV_1. in0 (transposed) or in1 uses the
     * NOC preferred for DRAM reads, the other operand the one preferred for DRAM writes.
     */
    const auto small_input_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    const auto large_input_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    const uint32_t ring_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(act_tensor, coord, attributes.cluster_axis);
    const bool ring = attributes.topology == ttnn::ccl::Topology::Ring;
    const bool has_next = attributes.ring_size > 1 && (ring || ring_index + 1 < attributes.ring_size);
    const bool has_previous = attributes.ring_size > 1 && (ring || ring_index > 0);
    return DmPlacement{
        .grid = attributes.config.has_value() ? attributes.config->compute_with_storage_grid_size
                                              : device.compute_with_storage_grid_size(),
        .transposed = transposed,
        // If transpose core grid, we parallelize M on cores_x and N on cores_y and swap the NOCs and RISCVs
        .in0_noc = transposed ? large_input_noc : small_input_noc,
        .in1_noc = transposed ? small_input_noc : large_input_noc,
        .num_workers_per_link = attributes.num_workers_per_link,
        // Fabric2D Linear keeps both directions, as Ring does: a rank sends its blocks one way and announces its entry
        // (the barrier in dm_in0_sender.cpp) to the rank that writes into it, the other way.
        .in0_mux_dirs = {has_next && (ring || fabric_2d || !has_previous), has_previous},
        .fsdp = attributes.fsdp_cluster_axis.has_value(),
    };
}

// The rank the kernels root their K walk at. With FSDP's (a+b) skewed sharding, device (tp = ring index, fsdp = FSDP
// ring index) holds K stripe (tp + fsdp) mod ring_size of both operands. Routing uses the physical ring index.
uint32_t k_walk_rank(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const ttnn::Tensor& act_tensor,
    const ttnn::MeshCoordinate& coord) {
    const uint32_t ring_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(act_tensor, coord, attributes.cluster_axis);
    if (!attributes.fsdp_cluster_axis.has_value()) {
        return ring_index;
    }
    return (ring_index +
            ttnn::ccl::get_linearized_index_from_physical_coord(act_tensor, coord, attributes.fsdp_cluster_axis)) %
           attributes.ring_size;
}

// The run args of one call: everything a program-cache hit may change, and the rank (constant per program, so a hit on
// a single-device program leaves it out).
ProgramRunArgs call_run_args(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const AllGatherMinimalMatmulAsyncInputs& tensor_args,
    const std::vector<ttnn::Tensor>& outputs,
    const DmPlacement& placement,
    const DmKernels& kernels,
    std::optional<uint32_t> rank) {
    const uint32_t M_tiles =
        ttnn::experimental::prim::agmm_m(attributes, tensor_args.input_tensor) / tt::constants::TILE_HEIGHT;
    const bool use_fused_ternary = attributes.fused_ternary_scalar.has_value();
    const uint32_t broadcast_ternary_b =
        use_fused_ternary ? broadcast_ternary_b_flag(tensor_args.fused_ternary_input_b.value()) : 0u;

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(kernels.in0.size() + kernels.in1.size() + 1);
    auto add_dm_kernels = [&](const std::vector<KernelSpecName>& names, bool is_output_writer) {
        for (const auto& name : names) {
            ProgramRunArgs::KernelRunArgs args{.kernel = name, .common_runtime_arg_values = {{"M_tiles", M_tiles}}};
            if (rank.has_value()) {
                args.common_runtime_arg_values.emplace("my_rank", *rank);
            }
            if (use_fused_ternary && !is_output_writer) {
                args.common_runtime_arg_values.emplace("broadcast_ternary_b", broadcast_ternary_b);
            }
            run_args.kernel_run_args.push_back(std::move(args));
        }
    };
    add_dm_kernels(kernels.in0, placement.transposed);
    add_dm_kernels(kernels.in1, !placement.transposed);
    ProgramRunArgs::KernelRunArgs compute_args{
        .kernel = K_COMPUTE, .common_runtime_arg_values = {{"M_tiles", M_tiles}}};
    if (use_fused_ternary) {
        compute_args.common_runtime_arg_values.emplace(
            "fused_ternary_scalar", std::bit_cast<uint32_t>(attributes.fused_ternary_scalar.value()));
        compute_args.common_runtime_arg_values.emplace("broadcast_ternary_b", broadcast_ternary_b);
    }
    run_args.kernel_run_args.push_back(std::move(compute_args));

    // Output layout: [ag_output, (optional: persistent_weight_buffer), chunks...]
    const size_t mm_outputs_start = placement.fsdp ? 2 : 1;
    run_args.tensor_args.emplace(TP_IN0, outputs.at(0).mesh_tensor());
    run_args.tensor_args.emplace(TP_IN3, tensor_args.input_tensor.mesh_tensor());
    if (placement.fsdp) {
        run_args.tensor_args.emplace(TP_IN1, outputs.at(1).mesh_tensor());
        run_args.tensor_args.emplace(TP_LOCAL_WEIGHT, tensor_args.weight_tensor.mesh_tensor());
    } else {
        run_args.tensor_args.emplace(TP_IN1, tensor_args.weight_tensor.mesh_tensor());
    }
    if (tensor_args.bias_tensor.has_value()) {
        run_args.tensor_args.emplace(TP_IN2, tensor_args.bias_tensor->mesh_tensor());
    }
    if (use_fused_ternary) {
        run_args.tensor_args.emplace(TP_TERNARY_A, tensor_args.fused_ternary_input_a.value().mesh_tensor());
        run_args.tensor_args.emplace(TP_TERNARY_B, tensor_args.fused_ternary_input_b.value().mesh_tensor());
    }
    for (size_t i = mm_outputs_start; i < outputs.size(); ++i) {
        run_args.tensor_args.emplace(output_param(i - mm_outputs_start), outputs[i].mesh_tensor());
    }

    run_args.global_semaphore_args.emplace(GS_OUT_READY_BACKWARD, std::cref(attributes.semaphore.at(0)));
    run_args.global_semaphore_args.emplace(GS_OUT_READY_FORWARD, std::cref(attributes.semaphore.at(1)));
    if (attributes.barrier_semaphore.has_value() && (placement.in0_mux_dirs[0] || placement.in0_mux_dirs[1])) {
        run_args.global_semaphore_args.emplace(GS_BARRIER, std::cref(*attributes.barrier_semaphore));
    }
    if (placement.fsdp) {
        run_args.global_semaphore_args.emplace(GS_FSDP_BACKWARD, std::cref(attributes.fsdp_semaphore.at(0)));
        run_args.global_semaphore_args.emplace(GS_FSDP_FORWARD, std::cref(attributes.fsdp_semaphore.at(1)));
    }
    return run_args;
}

// The rank of each device of a range that runs one program.
std::vector<ttnn::device_operation::DeviceRunArgs> per_device_ranks(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const ttnn::Tensor& act_tensor,
    const DmKernels& kernels,
    const ttnn::MeshCoordinateRange& range) {
    std::vector<ttnn::device_operation::DeviceRunArgs> per_device;
    if (range.shape().mesh_size() == 1) {
        return per_device;
    }
    for (const auto& coord : range) {
        const uint32_t rank = k_walk_rank(attributes, act_tensor, coord);
        ProgramRunArgs values;
        values.kernel_run_args.reserve(kernels.in0.size() + kernels.in1.size());
        for (const auto* names : {&kernels.in0, &kernels.in1}) {
            for (const auto& name : *names) {
                values.kernel_run_args.push_back(
                    ProgramRunArgs::KernelRunArgs{.kernel = name, .common_runtime_arg_values = {{"my_rank", rank}}});
            }
        }
        per_device.push_back({.device = coord, .values = std::move(values)});
    }
    return per_device;
}

}  // namespace

namespace detail {

static inline std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t> determine_default_block_sizes(
    uint32_t M, uint32_t K, uint32_t N, bool fp32_dest_acc_en) {
    (void)K;  // K not used for determining defaults currently
    uint32_t M_block_tiles = 8;
    uint32_t K_block_tiles = 8;
    uint32_t N_block_tiles = 8;

    uint32_t subblock_h = 2;
    uint32_t subblock_w = 2;
    if (!fp32_dest_acc_en) {
        if (N >= M) {
            subblock_h = 2;
            subblock_w = 4;
        } else {
            subblock_h = 4;
            subblock_w = 2;
        }
    }

    return {M_block_tiles, K_block_tiles, N_block_tiles, subblock_h, subblock_w};
}

// The fused GLU of a (gate, up) tile pair as the MoE experts' kernels take it (moe_block
// common/kernels/expert_activation.hpp): its kind and constants as named compile-time args of the compute kernel -
// SiTU-GLU with the caller's betas, else SiLU (swiglu_last_chunk's SwiGLU chunk: always SiLU, as validation refuses the
// betas without fuse_swiglu)
static void append_glu_activation_args(
    KernelSpec& compute_kernel, std::optional<float> situ_beta, std::optional<float> situ_linear_beta) {
    namespace moe_block = ttnn::operations::experimental::moe_block;
    const moe_block::ExpertActivation glu =
        situ_beta.has_value()
            ? moe_block::
                  ExpertActivation{.kind = moe_block::ExpertActivationKind::Situ, .beta = situ_beta, .linear_beta = situ_linear_beta}
            : moe_block::ExpertActivation{.kind = moe_block::ExpertActivationKind::Silu};
    auto& compute_args = compute_kernel.compile_time_args;
    compute_args.emplace(moe_block::kExpertActivationArgName, moe_block::expert_activation_code(glu.kind));
    for (const auto& [name, bits] : moe_block::expert_activation_constant_args(glu)) {
        compute_args.emplace(name, bits);
    }
}

// One program for `sender_device_coord`; the rank and the fabric routes are the only values in it that depend on the
// device beyond the muxes' targets.
static ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const AllGatherMinimalMatmulAsyncInputs& tensor_args,
    const std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinate& sender_device_coord) {
    const ttnn::Tensor& input_tensor = tensor_args.input_tensor;
    const ttnn::Tensor& weight_tensor = tensor_args.weight_tensor;
    const std::optional<ttnn::Tensor>& bias_tensor = tensor_args.bias_tensor;
    const std::optional<ttnn::Tensor>& fused_ternary_input_a = tensor_args.fused_ternary_input_a;
    const std::optional<ttnn::Tensor>& fused_ternary_input_b = tensor_args.fused_ternary_input_b;
    const auto& fused_activation = attributes.fused_activation;
    const auto& config = attributes.config;
    const auto& compute_kernel_config = attributes.compute_kernel_config;
    const uint32_t num_links = attributes.num_links;
    const uint32_t ring_size = attributes.ring_size;
    const ttnn::ccl::Topology topology = attributes.topology;
    const bool mcast = attributes.use_mcast;
    const uint32_t num_workers_per_link = attributes.num_workers_per_link;
    const uint32_t N_chunks = static_cast<uint32_t>(attributes.chunks);
    const std::vector<uint32_t>& chunk_sizes = attributes.chunk_sizes;
    const bool fuse_swiglu = attributes.fuse_swiglu;
    const bool gather_in1 = attributes.gather_in1;
    const bool transpose_b = attributes.transpose_b;
    const bool swiglu_last_chunk = attributes.swiglu_last_chunk;
    const bool fsdp_fused = attributes.fsdp_cluster_axis.has_value();

    // Output layout: [ag_output, (optional: persistent_weight_buffer), chunks...]
    const ttnn::Tensor& ag_output_tensor = tensor_return_value.at(0);
    const std::vector<ttnn::Tensor> mm_output_tensors(
        tensor_return_value.begin() + (fsdp_fused ? 2 : 1), tensor_return_value.end());

    const uint32_t ring_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, sender_device_coord, attributes.cluster_axis);
    const auto neighbour_coord = [&](int offset) {
        return ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, sender_device_coord, offset, topology, attributes.cluster_axis);
    };
    const std::optional<ttnn::MeshCoordinate> forward_coord = neighbour_coord(1);
    const std::optional<ttnn::MeshCoordinate> backward_coord = neighbour_coord(-1);

    const DmPlacement placement = dm_placement(attributes, tensor_args, sender_device_coord);
    const DmKernels kernels = dm_kernels(placement);
    const bool transpose_core_grid = placement.transposed;
    const auto grid_size = placement.grid;

    ProgramSpec spec;
    spec.name = "all_gather_minimal_matmul_async";
    auto* device = input_tensor.device();

    if (!config.has_value()) {
        log_debug(tt::LogOp, "No config provided, using default block sizes and core grid");
    }

    auto core_grid = tt::tt_metal::CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});

    bool use_bias = bias_tensor.has_value();
    // Derive from scalar presence, matching validate (which guarantees tensors are also present).
    bool use_fused_ternary = attributes.fused_ternary_scalar.has_value();

    /**
     * Determine dataformats, compute kernel config
     */
    auto in0_data_format = tt::tt_metal::datatype_to_dataformat_converter(ag_output_tensor.dtype());
    auto in0_tile_size = tt::tile_size(in0_data_format);
    auto in1_data_format = tt::tt_metal::datatype_to_dataformat_converter(weight_tensor.dtype());
    auto in1_tile_size = tt::tile_size(in1_data_format);
    auto output_data_format = tt::tt_metal::datatype_to_dataformat_converter(mm_output_tensors[0].dtype());
    auto out_tile_size = tt::tile_size(output_data_format);

    auto in2_data_format =
        use_bias ? tt::tt_metal::datatype_to_dataformat_converter(bias_tensor.value().dtype()) : in1_data_format;
    auto in2_tile_size = tt::tile_size(in2_data_format);

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);

    // Intermediate DFB dataformat is the same datatype as DST register.
    auto intermediate_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    auto intermediate_tile_size = tt::tile_size(intermediate_data_format);

    /**
     * in0: M_tiles x K_tiles
     * in0 is divided into blocks, which are M_block_tiles x K_block_tiles
     *
     * in1: K_tiles x N_tiles
     * in1 is divided into blocks, which are K_block_tiles x N_block_tiles
     *
     * output: M_tiles x N_tiles
     * output is divided into blocks, which are M_block_tiles x N_block_tiles
     *
     * Blocks are further subdivided into subblocks. The output block is subdivided into subblock_h x subblock_w
     * subblocks. The in0 and in1 blocks are accordingly subdivided on M and N.
     */

    auto in0_tensor_shape = ag_output_tensor.padded_shape();
    auto in1_tensor_shape = weight_tensor.padded_shape();
    // Fold activation (LHS) upper dimensions into rows: M_total = prod(upper dims) * M. M comes from
    // the input, not the gather buffer, so the buffer may be taller than this call's rows.
    uint32_t K = in0_tensor_shape[-1];
    uint32_t M = ttnn::operations::common::folded_rows(input_tensor);
    uint32_t N = in1_tensor_shape[-1];
    if (gather_in1) {
        // The slots hold in1 and in0 (see agmm_m): M is in1's N and N is in0's rows.
        M = input_tensor.padded_shape()[transpose_b ? -2 : -1];
        N = ttnn::operations::common::folded_rows(weight_tensor);
    }

    uint32_t M_tiles = M / tt::constants::TILE_HEIGHT;
    uint32_t K_tiles = K / tt::constants::TILE_WIDTH;
    uint32_t N_tiles = N / tt::constants::TILE_WIDTH;
    const uint32_t ag_capacity_M_tiles = ag_output_tensor.physical_volume() / K / tt::constants::TILE_HEIGHT;
    TT_FATAL(
        M_tiles <= ag_capacity_M_tiles,
        "all_gather_minimal_matmul_async gather buffer holds {} tile rows, fewer than the {} needed",
        ag_capacity_M_tiles,
        M_tiles);

    // Compute N_tiles_per_chunk for splitting
    const uint32_t N_tiles_per_chunk = N_tiles / N_chunks;

    auto [default_M_block_tiles, default_K_block_tiles, default_N_block_tiles, default_subblock_h, default_subblock_w] =
        determine_default_block_sizes(M, K, N, fp32_dest_acc_en);

    /**
     * TODO: Pick optimal subblock sizes. Currently a simple default is used.
     */
    uint32_t subblock_h = config.has_value() ? config.value().subblock_h : default_subblock_h;
    uint32_t subblock_w = config.has_value() ? config.value().subblock_w : default_subblock_w;
    if (gather_in1 && !config.has_value() && subblock_h < subblock_w) {
        std::swap(subblock_h, subblock_w);
    }

    uint32_t M_block_tiles = config.has_value() ? config.value().M_block_size : default_M_block_tiles;
    uint32_t K_block_tiles = config.has_value() ? config.value().K_block_size : default_K_block_tiles;
    uint32_t N_block_tiles = config.has_value() ? config.value().N_block_size : default_N_block_tiles;

    uint32_t in0_parallel_axis_cores = transpose_core_grid ? grid_size.x : grid_size.y;
    uint32_t in1_parallel_axis_cores = transpose_core_grid ? grid_size.y : grid_size.x;

    /**
     * We pad the input dimensions to the nearest multiple of the parallelization factor.
     *
     * Each core is assigned a certain number of tiles in M and N to compute.
     * Within a core, tiles are blocked by M_block_tiles and N_block_tiles.
     * Most output blocks are the full block size, but the last block in M or N can be partial.
     * The M split is not computed here: every kernel derives it on device from the M_tiles common
     * runtime arg and its in0 index (runtime_length.hpp), so one program serves every row count.
     */
    uint32_t padded_K_tiles = tt::round_up(K_tiles, K_block_tiles);

    // SwiGLU partitions on gate/up PAIRS (= output tiles) so a pair never splits across cores.
    uint32_t padded_N_tiles;
    if (fuse_swiglu) {
        uint32_t out_N_tiles = N_tiles / 2;
        uint32_t padded_out_N_tiles = tt::round_up(out_N_tiles, in1_parallel_axis_cores);
        padded_N_tiles = 2 * padded_out_N_tiles;
    } else {
        padded_N_tiles = tt::round_up(N_tiles, in1_parallel_axis_cores);
    }

    // K is sharded equally across devices (validated upstream: K_tiles % ring_size == 0).
    // Within a device, K_per_device tiles are processed in K_blocks_per_device blocks (div_up).
    // The last block per device may be a "tail" block of K_block_tail_tiles < K_block_tiles
    // when K_block_tiles does not divide K_tiles_per_device; otherwise tail == K_block_tiles.
    uint32_t K_tiles_per_device = K_tiles / ring_size;
    uint32_t K_blocks_per_device = tt::div_up(K_tiles_per_device, K_block_tiles);
    uint32_t K_block_tail_tiles = K_tiles_per_device - (K_blocks_per_device - 1) * K_block_tiles;
    uint32_t K_blocks = K_blocks_per_device * ring_size;

    uint32_t N_tiles_per_core = padded_N_tiles / in1_parallel_axis_cores;
    uint32_t N_blocks_per_core = tt::div_up(N_tiles_per_core, N_block_tiles);

    if (fuse_swiglu) {
        TT_FATAL(
            N_tiles % 2 == 0 && N_tiles_per_core % 2 == 0 && N_block_tiles % 2 == 0,
            "all_gather_minimal_matmul_async fuse_swiglu requires N_tiles ({}), N_tiles_per_core ({}) and "
            "N_block_tiles ({}) all even",
            N_tiles,
            N_tiles_per_core,
            N_block_tiles);
    }

    // Fabric2D / TorusXY: the kernels route by fabric node (chip, mesh) with HybridMeshPacketHeader instead of
    // by hop count. get_forward_backward_line_unicast_configuration already returns (mesh, chip) on 2D.
    const bool fabric_2d = tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*device));
    // Grouped N split (swiglu_last_chunk): per core, the N range is virtual, [A part | B part]; the kernels map it to
    // the physical columns (grp_phys_n).
    const bool grouped_n = swiglu_last_chunk;
    ttnn::experimental::prim::AgmmGroupedNSplit grp;
    if (grouped_n) {
        grp = ttnn::experimental::prim::agmm_grouped_n_split(
            chunk_sizes,
            transpose_core_grid,
            fabric_2d,
            mcast,
            topology == ttnn::ccl::Topology::Linear,
            M_tiles,
            M_block_tiles,
            N_block_tiles,
            in0_parallel_axis_cores,
            in1_parallel_axis_cores);
    }
    const auto [grp_a_tiles, grp_a_pc, grp_b_pc] = grp;

    log_debug(tt::LogOp, "N_tiles_per_core: {}", N_tiles_per_core);
    log_debug(tt::LogOp, "N_blocks_per_core: {}", N_blocks_per_core);

    uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;
    uint32_t in2_block_num_tiles = N_block_tiles;

    // DFB sizing: fixed depth-2 for in0/in1, single-buffered out/interm/in2.
    //
    // This reverts the OOM-causing part of #44982 — the adaptive L1-budget sizing that grew
    // in0 DFB depth up to 8x to fill L1 for perf. That budget is estimated from
    // lowest_occupied_compute_l1_address() (which falls back to the full l1_size_per_core when
    // no L1 buffers are placed yet) minus a fixed 64 KB margin; on systems where that estimate
    // is too optimistic, the depth-8 in0 DFB exceeds available L1 and OOMs. Fixed depth-2 is
    // sized purely from the matmul blocking and is safe on all systems.
    //
    // The PR's single-buffered output is KEPT (not reverted to 2x): it is what lets large-N
    // shapes such as chunks=3 QKV fit in L1; re-doubling it OOMs those here.
    const uint32_t double_buffer_factor = 2;
    uint32_t in0_dfb_num_tiles = in0_block_num_tiles * double_buffer_factor;
    uint32_t in1_dfb_num_tiles = in1_block_num_tiles * double_buffer_factor;
    // SwiGLU writes half the N tiles per block (one per gate/up pair); the intermediate
    // still holds the full (2N) block.
    uint32_t out_dfb_num_tiles = fuse_swiglu ? (out_block_num_tiles / 2) : out_block_num_tiles;  // single-buffered
    // Fabric2D Linear: the 1D path's one-way ring (each rank sends to rank - 1, rank 0 to the last rank), routed by
    // fabric node. The two ends of the line reach each other through it (linear_far_end_coord).
    const bool linear_2d = fabric_2d && topology == ttnn::ccl::Topology::Linear;
    // Direct output: the last K block packs straight to the output over its FP32 partials. Needs a plain output (no
    // bias, ternary or activation, nor swiglu_last_chunk's grouped split; the GLU is the one epilogue it takes, on
    // whole gate/up pairs: even subblocks), 1-tile-high subblocks, whole subblocks per N block.
    const bool direct_out = !gather_in1 && (!fuse_swiglu || subblock_w % 2 == 0) && !grouped_n && !use_bias &&
                            !use_fused_ternary && !fused_activation.has_value() && subblock_h == 1 &&
                            fp32_dest_acc_en && K_blocks > 1 && N_tiles_per_core % N_block_tiles == 0 &&
                            N_block_tiles % subblock_w == 0;
    // The GLU halves the output along N: a subblock of subblock_w gate/up tiles packs subblock_w / 2 output tiles.
    const uint32_t out_glu_div = fuse_swiglu ? 2 : 1;
    // With direct output, a core whose only output block is this one has it packed and written a row at a time, so one
    // row of output buffer is enough; frees M_block - 1 rows of L1 for larger K blocks.
    if (direct_out && N_blocks_per_core == 1 &&
        ttnn::experimental::prim::agmm_single_m_block(M_tiles, M_block_tiles, in0_parallel_axis_cores)) {
        out_dfb_num_tiles = N_block_tiles / out_glu_div;
    }
    uint32_t interm_dfb_num_tiles = out_block_num_tiles;  // not double buffered
    uint32_t in2_dfb_num_tiles = in2_block_num_tiles;     // not double buffered

    // The in0 fabric senders are the two cores at the end of each in0 chain, the injector the one at its start.
    TT_FATAL(
        placement.in0_chain_len() >= 3,
        "all_gather_minimal_matmul_async needs at least 3 cores along the in0 chain, got {}",
        placement.in0_chain_len());

    // The core-to-core relay's handshakes; the multicast pipes replace them.
    const auto relay_semaphores = [&](const char* operand) {
        Group<SemaphoreBinding> bindings;
        if (!mcast) {
            for (const char* role : {"sender", "receiver", "valid"}) {
                const SemaphoreSpecName name{fmt::format("{}_{}", operand, role)};
                spec.semaphores.push_back(
                    SemaphoreSpec{.unique_id = name, .target_nodes = tt::tt_metal::CoreRangeSet(core_grid)});
                bindings.push_back(SemaphoreBinding{.semaphore_spec_name = name, .accessor_name = *name});
            }
        }
        return bindings;
    };
    const Group<SemaphoreBinding> in0_semaphores = relay_semaphores("in0");
    const Group<SemaphoreBinding> in1_semaphores = relay_semaphores("in1");

    auto add_dfb = [&](const DFBSpecName& name, uint32_t tile_size, uint32_t num_tiles, tt::DataFormat data_format) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_size,
            .num_entries = num_tiles,
            .data_format_metadata = data_format,
        });
    };
    add_dfb(DFB_IN0, in0_tile_size, in0_dfb_num_tiles, in0_data_format);
    add_dfb(DFB_IN1, in1_tile_size, in1_dfb_num_tiles, in1_data_format);
    add_dfb(DFB_OUT, out_tile_size, out_dfb_num_tiles, output_data_format);
    add_dfb(DFB_INTERMEDIATE, intermediate_tile_size, interm_dfb_num_tiles, intermediate_data_format);
    if (use_bias) {
        add_dfb(DFB_IN2, in2_tile_size, in2_dfb_num_tiles, in2_data_format);
    }

    // The DFBs the compute kernel consumes, for its unpack modes
    std::vector<std::pair<DFBSpecName, tt::DataFormat>> compute_inputs = {
        {DFB_IN0, in0_data_format}, {DFB_IN1, in1_data_format}, {DFB_INTERMEDIATE, intermediate_data_format}};
    if (use_bias) {
        compute_inputs.emplace_back(DFB_IN2, in2_data_format);
    }
    if (use_fused_ternary) {
        auto ternary_a_data_format =
            tt::tt_metal::datatype_to_dataformat_converter(fused_ternary_input_a.value().dtype());
        auto ternary_a_tile_size = tt::tile_size(ternary_a_data_format);

        TT_FATAL(ternary_a_tile_size == in1_tile_size, "ternary_a_tile_size must be equal to in1_tile_size");
        TT_FATAL(ternary_a_data_format == in1_data_format, "ternary_a_data_format must be equal to in1_data_format");
        // Same as output block, not double buffered
        add_dfb(DFB_TERNARY_A, ternary_a_tile_size, out_block_num_tiles, ternary_a_data_format);

        auto ternary_b_data_format =
            tt::tt_metal::datatype_to_dataformat_converter(fused_ternary_input_b.value().dtype());
        // Single row (like bias), broadcast across M
        add_dfb(DFB_TERNARY_B, tt::tile_size(ternary_b_data_format), N_block_tiles, ternary_b_data_format);

        compute_inputs.emplace_back(DFB_TERNARY_A, ternary_a_data_format);
        compute_inputs.emplace_back(DFB_TERNARY_B, ternary_b_data_format);
    }

    // Mux
    auto [unicast_forward_args, unicast_backward_args] = ttnn::ccl::get_forward_backward_line_unicast_configuration(
        sender_device_coord, forward_coord, backward_coord, device);

    auto full_grid_size = device->compute_with_storage_grid_size();
    // The in0 sender axis is grouped by num_workers_per_link; each group owns one mux per
    // direction, so it must form exactly num_links groups (the last group may be short when the
    // axis isn't a multiple of num_workers_per_link).
    TT_FATAL(
        (in0_parallel_axis_cores + num_workers_per_link - 1) / num_workers_per_link == num_links,
        "The in0 sender axis ({}) must form exactly num_links ({}) groups of num_workers_per_link ({})",
        in0_parallel_axis_cores,
        num_links,
        num_workers_per_link);
    uint32_t num_mux_cores = num_links * 2;  // 2 being the number of directions

    // With FSDP every device has exactly one mux per (ring, link) — both axes are uni-rings (Linear, validated) — so
    // all of them fit on the last row, interleaved by parity: in0 link g -> ODD col (nwpl*g + 1), fsdp link g -> EVEN
    // col (nwpl*g). That leaves the matmul every row above. Collision-free for nwpl==2 (4 links exactly fill cols
    // 0..7).
    //
    // in0 on the ODD column (not even) is deliberate: in0's worker->mux write runs on NOC_0 (prefers
    // +x), and a group's chain-tail sender sits at the group's columns {2g, 2g+1}. Placing the mux at
    // 2g+1 keeps that write on the +x (with-grain) side; placing it at 2g (the group's left edge)
    // forced the odd-column sender to write -x against NOC_0, which measured ~11% slower on the fused
    // op. fsdp takes the even column; its relay write is column-matched (vertical) and m==0-gated, so
    // the +x/-x grain doesn't apply to it.
    TT_FATAL(
        !fsdp_fused || num_workers_per_link == 2,
        "FSDP's single-row mux interleave assumes num_workers_per_link==2 (got {})",
        num_workers_per_link);
    // Each group of num_workers_per_link in1 chains relays through its own link's mux.
    TT_FATAL(
        !fsdp_fused || in1_parallel_axis_cores <= num_workers_per_link * num_links,
        "FSDP: {} in1 chains need more than {} links of {} workers",
        in1_parallel_axis_cores,
        num_links,
        num_workers_per_link);

    // A mux must sit at the far end of the in0 forwarding chains it serves
    const bool in0_mux_in_column = !fsdp_fused && !transpose_core_grid && (grid_size.x < full_grid_size.x);
    const bool mux_index_on_x = !in0_mux_in_column;
    TT_FATAL(
        (mux_index_on_x ? full_grid_size.x : full_grid_size.y) >= num_mux_cores,
        "There are not enough cores along the mux axis ({}) for the number of mux cores requested ({})",
        mux_index_on_x ? full_grid_size.x : full_grid_size.y,
        num_mux_cores);

    const auto in0_mux_logical = [&](uint32_t link, uint32_t dir) -> tt::tt_metal::CoreCoord {
        if (fsdp_fused) {
            return tt::tt_metal::CoreCoord(num_workers_per_link * link + 1, full_grid_size.y - 1);
        }
        uint32_t idx = (num_workers_per_link * (link + 1)) - (1 - dir);
        const uint32_t wrap = in0_mux_in_column ? full_grid_size.y : full_grid_size.x;
        if (idx >= wrap) {
            idx -= wrap;
        }
        return in0_mux_in_column ? tt::tt_metal::CoreCoord(full_grid_size.x - 1, idx)
                                 : tt::tt_metal::CoreCoord(idx, full_grid_size.y - 1);
    };

    // all gather
    // scatter-write currently only supports 4 distinct noc addresses
    uint32_t max_target_noc_addresses_per_packet = 4;

    // for bfloat8_b, tile_num_per_link=6, we would need to send 2 packages, but they can be of size 3 instead of 4
    uint32_t num_pages_per_packet = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*device) / in0_tile_size;
    uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);

    log_debug(tt::LogOp, "M_tiles: {}", M_tiles);
    log_debug(tt::LogOp, "K_tiles: {}", K_tiles);
    log_debug(tt::LogOp, "padded_K_tiles: {}", padded_K_tiles);
    log_debug(tt::LogOp, "N_tiles: {}", N_tiles);
    log_debug(tt::LogOp, "padded_N_tiles: {}", padded_N_tiles);
    log_debug(tt::LogOp, "M_block_tiles: {}", M_block_tiles);
    log_debug(tt::LogOp, "K_block_tiles: {}", K_block_tiles);
    log_debug(tt::LogOp, "K_tiles_per_device: {}", K_tiles_per_device);
    log_debug(tt::LogOp, "K_blocks_per_device: {}", K_blocks_per_device);
    log_debug(tt::LogOp, "K_block_tail_tiles: {}", K_block_tail_tiles);
    log_debug(tt::LogOp, "N_block_tiles: {}", N_block_tiles);
    log_debug(tt::LogOp, "subblock_h: {}", subblock_h);
    log_debug(tt::LogOp, "subblock_w: {}", subblock_w);
    log_debug(tt::LogOp, "in0_tile_size: {}", in0_tile_size);
    log_debug(tt::LogOp, "in1_tile_size: {}", in1_tile_size);
    log_debug(tt::LogOp, "out_tile_size: {}", out_tile_size);
    log_debug(tt::LogOp, "in2_tile_size: {}", in2_tile_size);
    log_debug(tt::LogOp, "intermediate_tile_size: {}", intermediate_tile_size);
    log_debug(tt::LogOp, "intermediate_data_format: {}", intermediate_data_format);
    log_debug(tt::LogOp, "in0_dfb_num_tiles: {}", in0_dfb_num_tiles);
    log_debug(tt::LogOp, "in1_dfb_num_tiles: {}", in1_dfb_num_tiles);
    log_debug(tt::LogOp, "out_dfb_num_tiles: {}", out_dfb_num_tiles);
    log_debug(tt::LogOp, "direct_out: {}", direct_out);
    log_debug(tt::LogOp, "interm_dfb_num_tiles: {}", interm_dfb_num_tiles);

    std::map<std::string, std::string> defines;
    if (use_bias) {
        defines["FUSE_BIAS"] = "1";
    }
    // Added to `defines` before the per-kernel copies below (in0/in1/compute) so every
    // kernel containing output-writer or compute code sees FUSE_SWIGLU.
    if (fuse_swiglu) {
        defines["FUSE_SWIGLU"] = "1";
    }
    if (gather_in1) {
        defines["GATHER_IN1"] = "1";
        if (transpose_b) {
            defines["TRANSPOSE_B"] = "1";
        }
    }
    if (use_fused_ternary) {
        defines["FUSE_TERNARY"] = "1";

        // Workaround for LLK bug (https://github.com/tenstorrent/tt-llk/issues/1338)
        // - If ternary_b / gate is float32 then use unary_bcast (row broadcast) + mul_binary_tile (accurate)
        // - If ternary_b / gate is bfloat16 then use mul_tiles_bcast (row broadcast) (workaround)
        if (fused_ternary_input_b.value().dtype() == ttnn::DataType::FLOAT32) {
            defines["TERNARY_B_IS_FLOAT32"] = "1";
        }
    }
    // Per-chunk tile widths + prefix-sum offsets, as defines
    {
        std::vector<uint32_t> chunk_tile_widths;
        chunk_tile_widths.reserve(N_chunks);
        if (chunk_sizes.empty()) {
            chunk_tile_widths.assign(N_chunks, N_tiles / N_chunks);
        } else {
            for (const uint32_t width_elements : chunk_sizes) {
                chunk_tile_widths.push_back(width_elements / tt::constants::TILE_WIDTH);
            }
        }
        std::string widths_csv;
        std::string offsets_csv = "0";
        uint32_t running_offset = 0;
        for (size_t i = 0; i < chunk_tile_widths.size(); ++i) {
            widths_csv += (i == 0 ? "" : ",") + std::to_string(chunk_tile_widths[i]);
            running_offset += chunk_tile_widths[i];
            offsets_csv += "," + std::to_string(running_offset);
        }
        defines["CHUNK_TILE_WIDTHS"] = widths_csv;
        defines["CHUNK_TILE_OFFSETS"] = offsets_csv;
    }

    // in1 in 2-3 column chunks per K block, so compute starts on the first chunk while the rest is in flight. Needs one
    // N block per core and whole K blocks per device; chunk = widest whole-subblock split whose reads fit one trid.
    uint32_t in1_chunk_w = 0;
    if (mcast && N_blocks_per_core == 1 && N_tiles_per_core == N_block_tiles &&
        K_tiles_per_device % K_block_tiles == 0) {
        for (uint32_t w = subblock_w; 2 * w <= N_block_tiles; w += subblock_w) {
            if (N_block_tiles % w == 0 && N_block_tiles / w <= kMaxIn1Chunks &&
                w * K_block_tiles <= kMaxReadsPerTransactionId) {
                in1_chunk_w = w;
            }
        }
    }
    if (fabric_2d) {
        defines["FABRIC_2D"] = "1";
    }
    // Blackhole, full 32x32 tiles: one MOP run walks a whole reuse row of the subblock (row_mop of
    // matmul_block_init / matmul_block_k, api/compute/matmul.h).
    const auto full_tile = [](const tt::tt_metal::Tile& tile) {
        return tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH;
    };
    const bool row_mop = device->arch() == tt::ARCH::BLACKHOLE && full_tile(input_tensor.tensor_spec().tile()) &&
                         full_tile(weight_tensor.tensor_spec().tile());
    // The output tiles the compute publishes at a time
    const uint32_t out_piece_w = (direct_out ? subblock_w : N_block_tiles) / out_glu_div;
    if (grouped_n) {
        defines["GROUPED_N"] = "1";
        defines["GRP_A_TILES"] = std::to_string(grp_a_tiles);
        defines["GRP_A_PER_CORE"] = std::to_string(grp_a_pc);
        defines["GRP_B_PER_CORE"] = std::to_string(grp_b_pc);
        // Every (M, N) block accumulates K in the forward order, as the separate QKV and MLP-in ops do (each has one
        // N block per core, so it never reaches the ring's per-N-block K reversal), at the cost of the in0 reuse
        // between N blocks.
        defines["K_FORWARD_ONLY"] = "1";
        // Output-space chunk table for the writers: the SwiGLU chunk is half as wide as its weight columns.
        std::string w_out, o_out = "0";
        uint32_t run = 0;
        for (uint32_t c = 0; c < N_chunks; c++) {
            uint32_t w = chunk_sizes[c] / tt::constants::TILE_WIDTH;
            if (c + 1 == N_chunks) {
                w /= 2;
            }
            w_out += (c == 0 ? "" : ",") + std::to_string(w);
            run += w;
            o_out += "," + std::to_string(run);
        }
        defines["CHUNK_TILE_WIDTHS_OUT"] = w_out;
        defines["CHUNK_TILE_OFFSETS_OUT"] = o_out;
    }

    auto in0_defines = defines;
    in0_defines["READ_FROM_LOCAL_INPUT"] = "1";
    in0_defines["IS_IN0"] = "1";
    auto in1_defines = defines;
    if (fsdp_fused) {
        in1_defines["FSDP_FUSED"] = "1";
        in1_defines["IS_IN1"] = "1";
    }

    // Fabric2D Ring: both neighbours must be one link away (get_usable_topology already picks Linear on an open axis).
    if (fabric_2d && topology == ttnn::ccl::Topology::Ring) {
        const auto self_node = device->get_fabric_node_id(sender_device_coord);
        for (const auto& neighbour : {forward_coord, backward_coord}) {
            const auto node = device->get_fabric_node_id(neighbour.value());
            const auto direction = tt::tt_fabric::pipeline_get_forwarding_direction(*device, self_node, node);
            const auto adjacent = direction.has_value()
                                      ? tt::tt_fabric::pipeline_get_chip_neighbors(*device, self_node, *direction)
                                      : std::map<uint32_t, std::vector<uint32_t>>{};
            const auto chips = adjacent.find(*node.mesh_id);
            TT_FATAL(
                chips != adjacent.end() &&
                    std::find(chips->second.begin(), chips->second.end(), node.chip_id) != chips->second.end(),
                "all_gather_minimal_matmul_async: Fabric2D Ring needs the fabric to wrap this axis; use Linear");
        }
    }

    // Fabric2D Linear: rank 0 and the last rank address each other along the line, so the first hop must be the line
    // link; on an axis the fabric wraps it is not.
    std::optional<tt::tt_fabric::FabricNodeId> linear_far_end_node;
    if (linear_2d && (ring_index == 0 || ring_index == ring_size - 1)) {
        const int far_end_offset = static_cast<int>(ring_size) - 1;
        const auto linear_far_end_coord = neighbour_coord(ring_index == 0 ? far_end_offset : -far_end_offset);
        TT_FATAL(
            linear_far_end_coord.has_value(), "Fabric2D Linear: rank {} needs the far end of the line", ring_index);
        linear_far_end_node = device->get_fabric_node_id(*linear_far_end_coord);
        const auto& line_neighbour = ring_index == 0 ? forward_coord : backward_coord;
        TT_FATAL(line_neighbour.has_value(), "Fabric2D Linear needs a ring of at least 2 devices");
        const auto self_node = device->get_fabric_node_id(sender_device_coord);
        TT_FATAL(
            tt::tt_fabric::pipeline_get_forwarding_direction(*device, self_node, *linear_far_end_node) ==
                tt::tt_fabric::pipeline_get_forwarding_direction(
                    *device, self_node, device->get_fabric_node_id(*line_neighbour)),
            "all_gather_minimal_matmul_async: Fabric2D Linear needs the line's far end routed along the line; this "
            "axis wraps, so use Ring");
    }

    // Linear uni-ring routing: Dev 0's forward unicast routes N-1 hops to Dev N-1
    // (rather than 1 hop to Dev 1). fabric_set_unicast_route<false>(hdr, distance)
    // sends the packet to the device `distance` hops away, with no intermediate
    // deliveries.
    // On Fabric2D the same send is addressed to the last rank's fabric node.
    if (topology == ttnn::ccl::Topology::Linear && ring_index == 0) {
        if (linear_2d) {
            unicast_forward_args = {*linear_far_end_node->mesh_id, linear_far_end_node->chip_id};
        } else {
            unicast_forward_args[1] = ring_size - 1;  // distance_in_hops = N-1
        }
    }

    auto in3_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    auto in3_tile_size = tt::tile_size(in3_data_format);

    // FSDP: each rank relays the in1 blocks to the previous FSDP rank, rank 0 the N-1 hops to the last one, which
    // closes the virtual ring (as in0 above).
    std::array<uint32_t, 2> fsdp_unicast_args{};
    std::optional<ttnn::MeshCoordinate> fsdp_neighbour_coord;
    if (fsdp_fused) {
        const uint32_t fsdp_ring_index = ttnn::ccl::get_linearized_index_from_physical_coord(
            input_tensor, sender_device_coord, attributes.fsdp_cluster_axis);
        fsdp_neighbour_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor,
            sender_device_coord,
            fsdp_ring_index == 0 ? 1 : -1,
            attributes.fsdp_topology,
            attributes.fsdp_cluster_axis);
        fsdp_unicast_args = {0u, fsdp_ring_index == 0 ? attributes.fsdp_ring_size - 1 : 1u};
    }

    /**
     * Tensors. The program hash leaves the rows (and the row entry of the alignment) out of the tensors that carry the
     * activation's rows, unless they are sharded.
     */
    const auto add_tensor = [&](const TensorParamName& name, const ttnn::Tensor& tensor, bool rows_vary) {
        TT_FATAL(tensor.buffer() != nullptr, "all_gather_minimal_matmul_async requires an allocated {} buffer", *name);
        TensorParameter param{.unique_id = name, .spec = tensor.tensor_spec()};
        if (rows_vary && !tensor.is_sharded()) {
            param.relaxations = {.dynamic_tensor_shape = true, .relax_tensor_layout_alignment = true};
        }
        spec.tensor_parameters.push_back(std::move(param));
    };
    const auto bind_tensor = [](const TensorParamName& name) {
        return TensorBinding{.tensor_parameter_name = name, .accessor_name = *name};
    };
    Group<TensorBinding> in0_tensors = {bind_tensor(TP_IN0), bind_tensor(TP_IN3)};
    Group<TensorBinding> in1_tensors = {bind_tensor(TP_IN1)};
    // The data movement kernel of the smaller input writes the output; the other one reads the bias and ternaries.
    Group<TensorBinding>& writer_tensors = transpose_core_grid ? in0_tensors : in1_tensors;
    Group<TensorBinding>& reader_tensors = transpose_core_grid ? in1_tensors : in0_tensors;
    add_tensor(TP_IN0, ag_output_tensor, /*rows_vary=*/true);
    add_tensor(TP_IN3, input_tensor, /*rows_vary=*/true);
    // With FSDP, in1 is the persistent weight buffer, [K_full, N_local], which the FSDP gather fills; the weight is
    // this device's K slice of it.
    add_tensor(TP_IN1, fsdp_fused ? tensor_return_value.at(1) : weight_tensor, /*rows_vary=*/false);
    if (fsdp_fused) {
        add_tensor(TP_LOCAL_WEIGHT, weight_tensor, /*rows_vary=*/false);
        in1_tensors.push_back(bind_tensor(TP_LOCAL_WEIGHT));
    }
    if (use_bias) {
        add_tensor(TP_IN2, bias_tensor.value(), /*rows_vary=*/false);
        reader_tensors.push_back(bind_tensor(TP_IN2));
    }
    if (use_fused_ternary) {
        add_tensor(TP_TERNARY_A, fused_ternary_input_a.value(), /*rows_vary=*/true);
        add_tensor(TP_TERNARY_B, fused_ternary_input_b.value(), /*rows_vary=*/true);
        reader_tensors.push_back(bind_tensor(TP_TERNARY_A));
        reader_tensors.push_back(bind_tensor(TP_TERNARY_B));
    }
    KernelAdvancedOptions::TensorBindingSequence outputs{.sequence_name = "outputs"};
    for (size_t i = 0; i < mm_output_tensors.size(); ++i) {
        add_tensor(output_param(i), mm_output_tensors[i], /*rows_vary=*/true);
        writer_tensors.push_back(bind_tensor(output_param(i)));
        outputs.members.push_back(*output_param(i));
    }

    const auto add_global_semaphore = [&](Group<GlobalSemaphoreBinding>& bindings,
                                          const GlobalSemaphoreParamName& name) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = name});
        bindings.push_back(GlobalSemaphoreBinding{.global_semaphore_parameter_name = name, .accessor_name = *name});
    };
    Group<GlobalSemaphoreBinding> in0_global_semaphores;
    Group<GlobalSemaphoreBinding> in1_global_semaphores;
    Group<GlobalSemaphoreBinding> in0_barrier;  // in0 fabric senders only
    add_global_semaphore(in0_global_semaphores, GS_OUT_READY_BACKWARD);
    add_global_semaphore(in0_global_semaphores, GS_OUT_READY_FORWARD);
    if (attributes.barrier_semaphore.has_value() && (placement.in0_mux_dirs[0] || placement.in0_mux_dirs[1])) {
        add_global_semaphore(in0_barrier, GS_BARRIER);
    }
    if (fsdp_fused) {
        add_global_semaphore(in1_global_semaphores, GS_FSDP_BACKWARD);
        add_global_semaphore(in1_global_semaphores, GS_FSDP_FORWARD);
    }

    /**
     * Create kernels
     */
    const auto dfb_binding = [](const DFBSpecName& name, DFBEndpointType endpoint) {
        return DFBBinding{.dfb_spec_name = name, .accessor_name = *name, .endpoint_type = endpoint};
    };
    const auto producer_of = [&](const DFBSpecName& name) { return dfb_binding(name, DFBEndpointType::PRODUCER); };
    const auto consumer_of = [&](const DFBSpecName& name) { return dfb_binding(name, DFBEndpointType::CONSUMER); };

    /**
     * The receiver writer cores defer their writes in order to reduce NOC congestion.
     * Further, the amount of K_blocks they defer by depends on their core coordinate.
     * If we have core_grid.x cores, we'd want to evenly stride the K_blocks they defer by.
     * For first pass, it's easy enough to use core_grid.x
     */
    uint32_t k_blocks_per_core =
        tt::div_up(K_blocks, (transpose_core_grid ? in1_parallel_axis_cores : in0_parallel_axis_cores));

    // NOTE: Uniform per-core M/N ranges are required for DM forward handshakes to match across links.
    // If neighboring cores along a forwarding chain iterate different (M,N) counts, the sender can wait
    // for requests that the receiver will never issue, leading to deadlock. Keep the original uniform
    // div_up-based ranges for M and N.
    const KernelSpec::CompileTimeArgs dm_compile_time_args = {
        {"K_tiles", K_tiles},
        {"padded_K_tiles", padded_K_tiles},
        {"N_tiles", N_tiles},
        {"padded_N_tiles", padded_N_tiles},
        {"M_block_tiles", M_block_tiles},
        {"K_block_tiles", K_block_tiles},
        {"N_block_tiles", N_block_tiles},
        {"N_blocks_per_core", N_blocks_per_core},
        {"out_tile_size", out_tile_size},
        {"in2_tile_size", in2_tile_size},
        {"num_devices", ring_size},
        {"topology", static_cast<uint32_t>(topology)},
        {"N_chunks", N_chunks},
        {"N_tiles_per_chunk", N_tiles_per_chunk},
        {"K_tiles_per_device", K_tiles_per_device},
        {"K_block_tail_tiles", K_block_tail_tiles},
        {"in0_parallel_axis_cores", in0_parallel_axis_cores},
        {"out_piece_w", out_piece_w},
        // The grid each core computes its own position from (AgmmCore in matmul_dataflow_common.hpp)
        {"transpose_grid", transpose_core_grid},
        {"grid_x", static_cast<uint32_t>(grid_size.x)},
        {"N_tiles_per_core", N_tiles_per_core},
        {"k_blocks_per_core", k_blocks_per_core},
        {"K_blocks", K_blocks},
    };

    // The NoC coordinates of the grid's logical columns, then of its rows: a core finds its chain neighbours'
    // coordinates there (relay_chain in matmul_dataflow_common.hpp), which needs the logical-to-NoC map to be separable
    // in x and y.
    std::vector<uint32_t> grid_noc_coords;
    grid_noc_coords.reserve(grid_size.x + grid_size.y);
    for (uint32_t x = 0; x < grid_size.x; ++x) {
        grid_noc_coords.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core({x, 0}).x));
    }
    for (uint32_t y = 0; y < grid_size.y; ++y) {
        grid_noc_coords.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core({0, y}).y));
    }

    // The cores of each kernel, and the pairs of kernels that share cores
    std::map<uint32_t, std::vector<tt::tt_metal::CoreCoord>> in0_cores;
    std::map<uint32_t, std::vector<tt::tt_metal::CoreCoord>> in1_cores;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<tt::tt_metal::CoreRange>> cores_by_variants;
    for (const auto& core : corerange_to_cores(core_grid, std::nullopt, true)) {
        const auto noc_core = device->worker_core_from_logical_core(core);
        TT_FATAL(
            noc_core.x == grid_noc_coords[core.x] && noc_core.y == grid_noc_coords[grid_size.x + core.y],
            "all_gather_minimal_matmul_async: logical core {} is at NoC {}, not on its column's x and row's y",
            core,
            noc_core);
        const uint32_t in0_variant = placement.in0_variant(core);
        const uint32_t in1_variant = placement.in1_variant(core);
        in0_cores[in0_variant].push_back(core);
        in1_cores[in1_variant].push_back(core);
        cores_by_variants[{in0_variant, in1_variant}].emplace_back(core);
    }
    for (auto& [variants, ranges] : cores_by_variants) {
        spec.work_units.push_back(WorkUnitSpec{
            .name = fmt::format("{}_{}", *in0_kernel_name(variants.first), *in1_kernel_name(variants.second)),
            .kernels = {in0_kernel_name(variants.first), in1_kernel_name(variants.second), K_COMPUTE},
            .target_nodes = tt::tt_metal::CoreRangeSet(std::move(ranges)).merge_ranges()});
    }

    ProgramRunArgs run_args = call_run_args(
        attributes,
        tensor_args,
        tensor_return_value,
        placement,
        kernels,
        k_walk_rank(attributes, input_tensor, sender_device_coord));
    // call_run_args lists the in0 kernels, then the in1 kernels.
    size_t next_run_args = 0;

    // What every in0 (or every in1) kernel has; the caller adds the operand's own arguments.
    const auto make_dm_kernel = [&](const KernelSpecName& name, bool is_in0, bool is_injector) {
        const bool is_output_writer = is_in0 == transpose_core_grid;
        const auto noc = is_in0 ? placement.in0_noc : placement.in1_noc;
        KernelSpec kernel{
            .unique_id = name,
            .source = std::filesystem::path(
                is_in0 ? "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/device/kernels/"
                         "dm_in0_sender.cpp"
                       : "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/device/kernels/"
                         "dm_in1_sender_out.cpp"),
            .compiler_options = {.defines = KernelSpec::CompilerOptions::Defines(is_in0 ? in0_defines : in1_defines)},
            .dfb_bindings = {producer_of(is_in0 ? DFB_IN0 : DFB_IN1)},
            .semaphore_bindings = is_in0 ? in0_semaphores : in1_semaphores,
            .tensor_bindings = is_in0 ? in0_tensors : in1_tensors,
            .global_semaphore_bindings = is_in0 ? in0_global_semaphores : in1_global_semaphores,
            .compile_time_args = dm_compile_time_args,
            .runtime_arg_schema = {.common_runtime_arg_names = {"M_tiles", "my_rank"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = is_output_writer ? tt::tt_metal::DataMovementProcessor::RISCV_0
                                                          : tt::tt_metal::DataMovementProcessor::RISCV_1,
                            .noc = noc},
                },
        };
        auto& defines = kernel.compiler_options.defines;
        if (is_output_writer) {
            defines.emplace("IS_OUTPUT_WRITER", "1");
            kernel.dfb_bindings.push_back(consumer_of(DFB_OUT));
            kernel.advanced_options.tensor_binding_sequences.push_back(outputs);
        } else {
            if (use_bias) {
                kernel.dfb_bindings.push_back(producer_of(DFB_IN2));
            }
            if (use_fused_ternary) {
                kernel.dfb_bindings.push_back(producer_of(DFB_TERNARY_A));
                kernel.dfb_bindings.push_back(producer_of(DFB_TERNARY_B));
                kernel.runtime_arg_schema.common_runtime_arg_names.push_back("broadcast_ternary_b");
            }
        }
        if (mcast) {
            defines.emplace("USE_MCAST", "1");
        }
        auto& args = kernel.compile_time_args;
        args.emplace("is_injector_core", is_injector);
        if (is_in0) {
            args.emplace("in0_tile_size", in0_tile_size);
            args.emplace("in0_chain_len", placement.in0_chain_len());
            args.emplace("in0_chain_increasing", noc == tt::tt_metal::NOC::NOC_0);
        } else {
            args.emplace("in1_tile_size", in1_tile_size);
            args.emplace("in1_chunk_w", in1_chunk_w);
            args.emplace("in1_chain_len", placement.in1_chain_len());
            args.emplace("in1_chain_increasing", noc == tt::tt_metal::NOC::NOC_0);
        }
        return kernel;
    };
    // The kernel's fixed common args
    const auto add_common_arg = [&](KernelSpec& kernel, const char* name, uint32_t value) {
        kernel.runtime_arg_schema.common_runtime_arg_names.push_back(name);
        run_args.kernel_run_args[next_run_args].common_runtime_arg_values.emplace(name, value);
    };
    const auto push_dm_kernel = [&](KernelSpec kernel) {
        kernel.runtime_arg_schema.common_runtime_array_args.push_back(
            {.name = "noc_coords", .size = static_cast<uint32_t>(grid_noc_coords.size())});
        auto& args = run_args.kernel_run_args[next_run_args++];
        TT_FATAL(args.kernel == kernel.unique_id, "run args of {} listed for {}", args.kernel, kernel.unique_id);
        args.common_runtime_array_arg_values.emplace("noc_coords", grid_noc_coords);
        spec.kernels.push_back(std::move(kernel));
    };
    TT_FATAL(
        attributes.num_buffers_per_channel <= std::numeric_limits<uint8_t>::max(),
        "all_gather_minimal_matmul_async: num_buffers_per_channel ({}) must fit 8 bits",
        attributes.num_buffers_per_channel);
    // One mux per kernel of fabric senders; the first of its cores terminates it.
    const auto add_mux = [&](KernelSpec& kernel,
                             const tt::tt_metal::CoreCoord& mux_core,
                             uint32_t link,
                             const ttnn::MeshCoordinate& neighbour,
                             const std::array<uint32_t, 2>& route,
                             const std::vector<tt::tt_metal::CoreCoord>& clients) {
        const FabricMuxSpecName mux{fmt::format("{}_server", *kernel.unique_id)};
        spec.advanced_options.fabric_muxes.push_back(FabricMuxSpec{
            .unique_id = mux,
            .node = mux_core,
            .target = ttnn::operations::ccl::common::get_fabric_target(
                *device, device->get_fabric_node_id(sender_device_coord), device->get_fabric_node_id(neighbour)),
            .link = link,
            .num_buffers_per_client = static_cast<uint8_t>(attributes.num_buffers_per_channel),
            .version_specific_config =
                FabricMuxSpecV1Config{
                    .noc = tt::tt_metal::NOC::RISCV_1_default,
                    .termination_master = {.kernel = kernel.unique_id, .node = clients.front()}},
        });
        kernel.advanced_options.fabric_mux_bindings.push_back(
            FabricMuxBinding{.fabric_mux_spec_name = mux, .accessor_name = "mux"});
        kernel.compiler_options.defines.emplace("USE_MUX", "1");
        // Common args: every device builds the same binary.
        add_common_arg(kernel, "route_mesh_id", route[0]);
        add_common_arg(kernel, "route_chip_id", route[1]);
    };

    for (const uint32_t variant : kernels.in0_variants) {
        KernelSpec kernel =
            make_dm_kernel(in0_kernel_name(variant), /*is_in0=*/true, variant == DmPlacement::kInjector);
        if (variant >= DmPlacement::kFirstMux) {
            const uint32_t link = (variant - DmPlacement::kFirstMux) / 2;
            const uint32_t dir = (variant - DmPlacement::kFirstMux) % 2;
            const auto& neighbour = dir ? backward_coord : forward_coord;
            add_mux(
                kernel,
                in0_mux_logical(link, dir),
                link,
                neighbour.value(),
                dir ? unicast_backward_args : unicast_forward_args,
                in0_cores.at(variant));
            kernel.compile_time_args.emplace("in3_tile_size", in3_tile_size);
            kernel.compile_time_args.emplace("num_tiles_to_write_per_packet", num_tiles_to_write_per_packet);
            kernel.compile_time_args.emplace("to_previous_rank", dir);
            if (!in0_barrier.empty()) {
                kernel.compiler_options.defines.emplace("HAS_BARRIER", "1");
                kernel.global_semaphore_bindings.push_back(in0_barrier.front());
            }
            if (fabric_2d) {
                // A core waits for the device it writes into and announces to the one writing into it (Linear: r writes
                // to r - 1, rank 0 to the last rank).
                bool sends = true;
                std::optional<tt::tt_fabric::FabricNodeId> announce_node = device->get_fabric_node_id(*neighbour);
                if (linear_2d) {
                    if (dir == 0) {
                        sends = ring_index == 0;
                    } else {
                        announce_node = (ring_index == ring_size - 1) ? linear_far_end_node : std::nullopt;
                    }
                }
                kernel.compile_time_args.emplace("in0_dfb_blocks", double_buffer_factor);
                add_common_arg(kernel, "fabric_sends", sends);
                add_common_arg(kernel, "fabric_announces", announce_node.has_value());
                add_common_arg(kernel, "announce_mesh_id", announce_node.has_value() ? *announce_node->mesh_id : 0u);
                add_common_arg(kernel, "announce_chip_id", announce_node.has_value() ? announce_node->chip_id : 0u);
            }
        }
        push_dm_kernel(std::move(kernel));
    }
    for (const uint32_t variant : kernels.in1_variants) {
        const auto& cores = in1_cores.at(variant);
        // An FSDP relay core in its chain's first column is the injector too.
        const bool is_injector = placement.in0_idx(cores.front()) == 0;
        KernelSpec kernel = make_dm_kernel(in1_kernel_name(variant), /*is_in0=*/false, is_injector);
        if (variant >= DmPlacement::kFirstMux) {
            const uint32_t link = variant - DmPlacement::kFirstMux;
            add_mux(
                kernel,
                tt::tt_metal::CoreCoord(num_workers_per_link * link, full_grid_size.y - 1),
                link,
                fsdp_neighbour_coord.value(),
                fsdp_unicast_args,
                cores);
        }
        push_dm_kernel(std::move(kernel));
    }

    auto compute_defines = defines;
    if (topology == ttnn::ccl::Topology::Linear) {
        compute_defines["IS_LINEAR"] = "1";
    }
    std::map<std::string, std::string> compute_activation_defines;
    if (fused_activation.has_value()) {
        compute_activation_defines = ttnn::operations::unary::utils::get_defines(
            fused_activation.value().op_type,
            fused_activation.value().params,
            "ACTIVATION",
            "fused_act_dst_id",
            mm_output_tensors[0].dtype());
    }
    compute_defines.merge(compute_activation_defines);

    auto compute_hw_config = to_compute_hardware_config(compute_kernel_config);
    if (fp32_dest_acc_en) {
        // With a 32-bit DEST every consumed Float32 DFB names its unpack mode. Direct output reloads the partials
        // straight into DEST.
        for (const auto& [dfb, data_format] : compute_inputs) {
            if (data_format == tt::DataFormat::Float32) {
                compute_hw_config.unpack_modes.emplace(
                    dfb,
                    direct_out && dfb == DFB_INTERMEDIATE ? tt::tt_metal::UnpackMode::UnpackToDest
                                                          : tt::tt_metal::UnpackMode::UnpackToSrc);
            }
        }
    }
    KernelSpec compute_kernel{
        .unique_id = K_COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/device/kernels/compute.cpp"),
        .compiler_options =
            {.defines = KernelSpec::CompilerOptions::Defines(compute_defines),
             .opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
        // The compute packs its partials into the intermediate DFB and reads them back.
        .dfb_bindings = {producer_of(DFB_OUT), producer_of(DFB_INTERMEDIATE)},
        .compile_time_args =
            {{"K_num_blocks", K_blocks},
             {"M_block_tiles", M_block_tiles},
             {"K_block_tiles", K_block_tiles},
             {"N_block_tiles", N_block_tiles},
             {"N_blocks_per_core", N_blocks_per_core},
             {"subblock_h", subblock_h},
             {"subblock_w", subblock_w},
             {"in0_parallel_axis_cores", in0_parallel_axis_cores},
             {"row_mop", row_mop},
             {"direct_out", direct_out},
             {"in1_chunk_w", in1_chunk_w},
             {"out_piece_w", out_piece_w},
             {"transpose_grid", transpose_core_grid},
             {"N_tiles_per_core", N_tiles_per_core}},
        .runtime_arg_schema = {.common_runtime_arg_names = {"M_tiles"}},
        .hw_config = std::move(compute_hw_config),
    };
    for (const auto& [dfb, data_format] : compute_inputs) {
        compute_kernel.dfb_bindings.push_back(consumer_of(dfb));
    }
    if (use_fused_ternary) {
        compute_kernel.runtime_arg_schema.common_runtime_arg_names.push_back("fused_ternary_scalar");
        compute_kernel.runtime_arg_schema.common_runtime_arg_names.push_back("broadcast_ternary_b");
    }
    if (fuse_swiglu || grouped_n) {
        append_glu_activation_args(compute_kernel, attributes.situ_beta, attributes.situ_linear_beta);
    }
    spec.kernels.push_back(std::move(compute_kernel));

    // Each block goes from its sender core across its row or column of the grid (in1 down the columns, in0 along the
    // rows; the other way round on a transposed grid).
    if (mcast) {
        const auto pipe = [&](tt::tt_metal::NOC noc, bool along_columns, bool handshake) {
            return ttnn::kernel_lib::host::Mcast(
                *device,
                ttnn::kernel_lib::host::McastConfig{.noc = noc, .handshake = handshake},
                tt::tt_metal::CoreRangeSet(core_grid),
                along_columns ? grid_size.y : grid_size.x,
                ttnn::kernel_lib::host::McastFixedSenderConfig{},
                along_columns ? ttnn::kernel_lib::host::McastCoreOrder::ColumnMajor
                              : ttnn::kernel_lib::host::McastCoreOrder::RowMajor);
        };
        pipe(placement.in1_noc, !transpose_core_grid, /*handshake=*/true).attach(spec, run_args, "in1", kernels.in1);
        // A block's later in1 column chunks: one pipe each, no handshake (the first chunk's covers the block).
        for (uint32_t chunk = 1; chunk < kMaxIn1Chunks; ++chunk) {
            pipe(placement.in1_noc, !transpose_core_grid, /*handshake=*/false)
                .attach(spec, run_args, fmt::format("in1_chunk{}", chunk), kernels.in1);
        }
        pipe(placement.in0_noc, transpose_core_grid, /*handshake=*/true).attach(spec, run_args, "in0", kernels.in0);
    }

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace detail

namespace ttnn::experimental::prim {

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t> default_block_sizes(
    uint32_t M, uint32_t K, uint32_t N, bool fp32_dest_acc_en) {
    return ::detail::determine_default_block_sizes(M, K, N, fp32_dest_acc_en);
}

AgmmGroupedNSplit agmm_grouped_n_split(
    const std::vector<uint32_t>& chunk_sizes,
    bool transpose_core_grid,
    bool fabric_2d,
    bool mcast,
    bool linear,
    uint32_t M_tiles,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t in0_parallel_axis_cores,
    uint32_t in1_parallel_axis_cores) {
    TT_FATAL(!(fabric_2d || mcast || linear), "swiglu_last_chunk is proven on the 1D fabric Ring unicast path only");
    TT_FATAL(transpose_core_grid, "swiglu_last_chunk needs the transposed core grid (M > N or force_transpose)");
    AgmmGroupedNSplit split;
    for (size_t c = 0; c + 1 < chunk_sizes.size(); c++) {
        TT_FATAL(
            (chunk_sizes[c] / tt::constants::TILE_WIDTH) % N_block_tiles == 0,
            "swiglu_last_chunk: chunk {} width must be a multiple of N_block {}",
            c,
            N_block_tiles);
        split.a_tiles += chunk_sizes[c] / tt::constants::TILE_WIDTH;
    }
    const uint32_t b_tiles = chunk_sizes.back() / tt::constants::TILE_WIDTH;
    TT_FATAL(
        split.a_tiles % in1_parallel_axis_cores == 0 && b_tiles % in1_parallel_axis_cores == 0,
        "swiglu_last_chunk: group widths A {} / B {} tiles must split evenly over the {} N cores",
        split.a_tiles,
        b_tiles,
        in1_parallel_axis_cores);
    split.a_per_core = split.a_tiles / in1_parallel_axis_cores;
    split.b_per_core = b_tiles / in1_parallel_axis_cores;
    TT_FATAL(
        N_block_tiles % 2 == 0 && split.a_per_core % N_block_tiles == 0 && split.b_per_core % N_block_tiles == 0,
        "swiglu_last_chunk: N_block {} must be even and divide both per-core group widths A {} / B {}",
        N_block_tiles,
        split.a_per_core,
        split.b_per_core);
    // A SwiGLU (B) block takes half an output block, an A block a whole one read contiguously: an odd B block count
    // per core leaves the next M block's first A block reading past the end of the one-block output buffer.
    TT_FATAL(
        (split.b_per_core / N_block_tiles) % 2 == 0 ||
            agmm_single_m_block(M_tiles, M_block_tiles, in0_parallel_axis_cores),
        "swiglu_last_chunk: {} SwiGLU blocks per core (odd) need a single M block per core",
        split.b_per_core / N_block_tiles);
    return split;
}

// Whether one program serves the whole range, with the rank per device: on a 1D Ring the devices' programs differ in
// nothing else, provided that their muxes send the same way. (Fabric2D muxes and routes name the peer's fabric node,
// a line's ends differ, and so do FSDP's.)
static bool one_program_for_range(
    const AllGatherMinimalMatmulAsyncParams& attributes,
    const ttnn::Tensor& act_tensor,
    const ttnn::MeshCoordinateRange& range) {
    const auto& device = *act_tensor.device();
    if (range.shape().mesh_size() == 1 || attributes.topology != ttnn::ccl::Topology::Ring ||
        attributes.fsdp_cluster_axis.has_value() ||
        tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(device))) {
        return false;
    }
    for (const int offset : {1, -1}) {
        std::optional<tt::tt_metal::experimental::FabricTarget> first_target;
        for (const auto& coord : range) {
            const auto neighbour = ttnn::ccl::get_physical_neighbor_from_physical_coord(
                act_tensor, coord, offset, attributes.topology, attributes.cluster_axis);
            const auto target = ttnn::operations::ccl::common::get_fabric_target(
                device, device.get_fabric_node_id(coord), device.get_fabric_node_id(neighbour.value()));
            if (first_target.has_value() && *first_target != target) {
                return false;
            }
            first_target = target;
        }
    }
    return true;
}

ttnn::device_operation::MeshWorkloadArtifacts AllGatherMinimalMatmulAsyncProgramFactory::create_mesh_workload_artifacts(
    const AllGatherMinimalMatmulAsyncParams& operation_attributes,
    const AllGatherMinimalMatmulAsyncInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto& act_tensor = tensor_args.input_tensor;
    for (const auto& range : tensor_coords.ranges()) {
        if (one_program_for_range(operation_attributes, act_tensor, range)) {
            auto program =
                ::detail::build_program_at(operation_attributes, tensor_args, tensor_return_value, range.start_coord());
            program.range = range;
            program.per_device_run_params = per_device_ranks(
                operation_attributes,
                act_tensor,
                dm_kernels(dm_placement(operation_attributes, tensor_args, range.start_coord())),
                range);
            artifacts.programs.push_back(std::move(program));
            continue;
        }
        for (const auto& coord : range) {
            artifacts.programs.push_back(
                ::detail::build_program_at(operation_attributes, tensor_args, tensor_return_value, coord));
        }
    }
    return artifacts;
}

ttnn::device_operation::RangeRunArgs AllGatherMinimalMatmulAsyncProgramFactory::override_runtime_arguments(
    const AllGatherMinimalMatmulAsyncParams& operation_attributes,
    const AllGatherMinimalMatmulAsyncInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRange& range) {
    const DmPlacement placement = dm_placement(operation_attributes, tensor_args, range.start_coord());
    const DmKernels kernels = dm_kernels(placement);
    std::optional<uint32_t> rank;
    if (range.shape().mesh_size() > 1) {
        rank = k_walk_rank(operation_attributes, tensor_args.input_tensor, range.start_coord());
    }
    return {
        .base = call_run_args(operation_attributes, tensor_args, tensor_return_value, placement, kernels, rank),
        .per_device = per_device_ranks(operation_attributes, tensor_args.input_tensor, kernels, range),
    };
}

}  // namespace ttnn::experimental::prim
