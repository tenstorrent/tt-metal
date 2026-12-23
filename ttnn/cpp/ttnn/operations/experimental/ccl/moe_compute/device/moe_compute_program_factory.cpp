// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_compute_program_factory.hpp"
#include "moe_compute_device_operation_types.hpp"
#include "moe_compute_device_operation.hpp"
#include "ttnn/operations/experimental/ccl/moe/selective_reduce_combine/device/selective_reduce_combine_device_operation_types.hpp"

#include "ttnn/global_semaphore.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <array>
#include <bit>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt_stl/indestructible.hpp>
#include <tt-umd/types/arch.hpp>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/workload_descriptor.hpp>
#include <cstdlib>
#include <string>

#include "ttnn/operations/experimental/ccl/moe_compute/moe_core_placement.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

namespace {
// DSV4.1-Flash tuning knobs (read from the environment; override the op arguments):
// MOE_COMPUTE_FP32_ACC=1 accumulates the matmuls in fp32 DEST, MOE_COMPUTE_FIDELITY=LoFi|HiFi2|HiFi3|HiFi4,
// MOE_COMPUTE_APPROX=0 disables approximate math, MOE_COMPUTE_BFP8_WEIGHTS=1 reads bfloat8_b instead of bfloat4_b
// weights.
inline bool moe_compute_env_flag(const char* name, bool default_value) {
    const char* v = std::getenv(name);
    return v == nullptr ? default_value : std::string(v) != "0";
}
inline uint32_t moe_compute_env_uint(const char* name, uint32_t default_value) {
    const char* v = std::getenv(name);
    return (v == nullptr || *v == '\0') ? default_value : static_cast<uint32_t>(std::atoi(v));
}
inline tt::tt_metal::MathFidelity moe_compute_env_fidelity(tt::tt_metal::MathFidelity default_value) {
    const char* v = std::getenv("MOE_COMPUTE_FIDELITY");
    if (v == nullptr) {
        return default_value;
    }
    const std::string f(v);
    if (f == "HiFi2") {
        return tt::tt_metal::MathFidelity::HiFi2;
    }
    if (f == "HiFi3") {
        return tt::tt_metal::MathFidelity::HiFi3;
    }
    if (f == "HiFi4") {
        return tt::tt_metal::MathFidelity::HiFi4;
    }
    return tt::tt_metal::MathFidelity::LoFi;
}
}  // namespace

namespace {

// Kernel order: tilize reader/writer/compute, matmul dm0/dm1/compute, then combine reader [mux] writer.
constexpr uint32_t kTilizeReaderKernelIdx = 0;
constexpr uint32_t kTilizeWriterKernelIdx = 1;
constexpr uint32_t kTilizeComputeKernelIdx = 2;
constexpr uint32_t kMatmulDm0KernelIdx = 3;
constexpr uint32_t kMatmulDm1KernelIdx = 4;
constexpr uint32_t kMatmulComputeKernelIdx = 5;
constexpr uint32_t kCombineKernelBase = 6;
// Combine reader, then writer. Fabric Mux V2 kernels (FullCcl only) are appended after the writer.
constexpr uint32_t kCombineWriterKernelIdx = kCombineKernelBase + 1;

void push_cb(
    tt::tt_metal::ProgramDescriptor& desc,
    uint32_t cb_index,
    const tt::tt_metal::CoreRangeSet& core_ranges,
    uint32_t page_size,
    uint32_t num_pages,
    tt::DataFormat data_format,
    tt::tt_metal::Buffer* buffer = nullptr) {
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = core_ranges,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_index),
            .data_format = data_format,
            .page_size = page_size,
        }}},
        .buffer = buffer,
    });
}

inline uint32_t non_tile_cb_page_size(tt::DataFormat data_format, uint32_t l1_alignment) {
    return std::max({tt::datum_size(data_format), l1_alignment, CIRCULAR_BUFFER_COMPUTE_WORD_SIZE});
}

uint32_t get_num_pages_st(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().num_pages(); }

uint32_t get_page_size_st(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().page_size(); }

uint32_t get_aligned_page_size_st(const ttnn::Tensor& tensor) {
    return (uint32_t)tensor.mesh_buffer().aligned_page_size();
}

uint32_t get_num_rows_st(const ttnn::Tensor& tensor) {
    auto logical_volume = tensor.logical_shape().volume();
    auto hidden_size = tensor.logical_shape()[-1];
    TT_FATAL(logical_volume % hidden_size == 0, "Logical volume must be divisible by hidden size");
    return logical_volume / hidden_size;
}

std::tuple<
    std::vector<tt::tt_metal::CoreCoord>,  // T cores
    std::vector<tt::tt_metal::CoreCoord>,  // MM cores
    tt::tt_metal::CoreRangeSet,            // T tt::tt_metal::CoreRangeSet
    tt::tt_metal::CoreRangeSet,            // MM tt::tt_metal::CoreRangeSet
    tt::tt_metal::CoreRangeSet,            // T + MM tt::tt_metal::CoreRangeSet
    tt::tt_metal::CoreRangeSet,            // Combine tt::tt_metal::CoreRangeSet
    tt::tt_metal::CoreRangeSet,            // C + MM tt::tt_metal::CoreRangeSet
    tt::tt_metal::CoreRangeSet,            // All worker cores (T + MM + C)
    std::vector<tt::tt_metal::CoreCoord>,  // Combine vector of CoreCoord
    tt::tt_metal::CoreRange,               // T bounding box
    tt::tt_metal::CoreRange>               // MM bounding box
get_cores(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    uint32_t bh_ring_size,
    const tt::tt_metal::CoreRangeSet& mux_core_range_set) {
    const auto selection = ttnn::operations::ccl::common::select_moe_compute_cores(
        mesh_device, combine_token_parallel_cores, combine_data_parallel_cores, hidden_size, mux_core_range_set, bh_ring_size);

    return {
        selection.tilize_cores,
        selection.matmul_cores,
        selection.tilize_core_range_set,
        selection.matmul_core_range_set,
        selection.tilize_matmul_core_range_set,
        selection.combine_core_range_set,
        selection.combine_matmul_core_range_set,
        selection.all_worker_cores_range_set,
        selection.combine_cores,
        selection.tilize_bounding_box,
        selection.matmul_bounding_box};
}

std::string serialize_physical_core_coords(const std::vector<ttnn::CoreCoord>& cores, const ttnn::MeshDevice& device) {
    std::vector<uint32_t> flat_physical_core_coords;
    flat_physical_core_coords.reserve(2 * cores.size());

    for (const auto& c : cores) {
        const auto pc = device.worker_core_from_logical_core(c);
        flat_physical_core_coords.push_back(pc.x);
        flat_physical_core_coords.push_back(pc.y);
    }

    return ttnn::operations::ccl::common::stringify(flat_physical_core_coords);
}
}  // namespace

namespace ttnn::experimental::prim {

using ttnn::experimental::ccl::add_semaphore_descriptor;

// expose a helper function so callers know what cores are available for subsequently running a2a combine.
// Combine cores are selected dynamically based on hidden_size (for tilize core count) and mux_core_range_set
// (for core avoidance). Layout overlap (tilize/matmul/combine bboxes) is checked in get_cores() at program
// build time, so callers that subsequently invoke the op still get the assert coverage.
std::vector<ttnn::CoreCoord> get_moe_combine_cores(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    const uint32_t bh_ring_size) {
    const auto selection = ttnn::operations::ccl::common::select_moe_compute_cores(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        bh_ring_size);
    return selection.combine_cores;
}

ttnn::CoreCoord get_moe_tilize_drain_core(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    const uint32_t bh_ring_size) {
    const auto selection = ttnn::operations::ccl::common::select_moe_compute_cores(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        bh_ring_size);
    TT_FATAL(!selection.tilize_cores.empty(), "moe_compute tilize drain core selection returned no tilize cores");
    return selection.tilize_cores.at(0);
}

ttnn::CoreRange get_moe_worker_mcast_bounding_box(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    const uint32_t bh_ring_size) {
    const auto selection = ttnn::operations::ccl::common::select_moe_compute_cores(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        bh_ring_size);
    return selection.all_worker_cores_range_set.bounding_box();
}

MoECombineBarrierInfo moe_combine_barrier_info(
    const ttnn::MeshDevice& mesh_device,
    const std::vector<ttnn::CoreCoord>& combine_cores,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t cluster_axis,
    const uint32_t num_links,
    const tt::tt_fabric::Topology topology) {
    // compute_worker_layout keeps all combine_data_parallel_cores segments or fails the build, so the combine's
    // workers are the first tp * dp combine cores, split evenly over the links (plan_combine_fabric).
    const uint32_t num_workers = combine_token_parallel_cores * combine_data_parallel_cores;
    TT_FATAL(
        num_links > 0 && num_workers % num_links == 0 && num_workers <= combine_cores.size(),
        "moe_combine_barrier_info: {} combine workers over {} links, {} combine cores",
        num_workers,
        num_links,
        combine_cores.size());
    const uint32_t num_workers_per_link = num_workers / num_links;
    MoECombineBarrierInfo info;
    info.link_sync_cores.reserve(num_links);
    for (uint32_t link = 0; link < num_links; ++link) {
        info.link_sync_cores.push_back(combine_cores.at(link * num_workers_per_link));
    }
    // combine_fabric.hpp: replicate_group_devices = num_devices / (axis 0 ? mesh_cols : mesh_rows), and a ring delivers
    // the antipodal device's increment from both directions.
    const auto& view = mesh_device.get_view();
    const auto replicate_factor = static_cast<uint32_t>(cluster_axis == 0 ? view.num_cols() : view.num_rows());
    const uint32_t replicate_group_devices = static_cast<uint32_t>(view.num_devices()) / replicate_factor;
    info.expected_increments =
        topology == tt::tt_fabric::Topology::Linear ? replicate_group_devices - 1 : replicate_group_devices;
    return info;
}

tt::tt_metal::ProgramDescriptor build_moe_compute_program_descriptor(
    const MoEComputeParams& args,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const MoEComputeInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& mesh_coordinates,
    const std::optional<GlobalSemaphore>& init_barrier_semaphore,
    const std::optional<GlobalSemaphore>& final_barrier_semaphore);

tt::tt_metal::WorkloadDescriptor MoEComputeMeshWorkloadFactory::create_workload_descriptor(
    const MoEComputeParams& args,
    const MoEComputeInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;

    constexpr auto combine_core_range_set_return_index = 5;
    constexpr auto combine_cores_return_index = 8;

    auto* mesh_device = tensor_args.tilize_input_tensor.device();
    const auto& tilize_input_shape = tensor_args.tilize_input_tensor.tensor_spec().logical_shape();
    const uint32_t hidden_size = tilize_input_shape[-1];

    std::optional<GlobalSemaphore> init_barrier_semaphore;
    std::optional<GlobalSemaphore> final_barrier_semaphore;

    // Only FullCcl needs cross-device barrier semaphores (and the host sync to publish them).
    // SingleDevice's writer compiles out all init/final barrier handling under LOCAL_COMBINE, so
    // there is nothing to allocate; the per-coord build passes a placeholder address of 0 to the
    // combine builder for that path. ComputeOnly and SingleCluster skip the combine stage entirely.
    if (args.path == MoEComputePath::FullCcl) {
        // combine_params.has_value() is checked in validate_on_program_cache_miss.
        // mux_core_range_set comes from combine_params (empty for SingleDevice).
        const auto core_ret = get_cores(
            mesh_device,
            args.num_token_parallel_cores,
            args.num_data_parallel_cores,
            hidden_size,
            args.bh_ring_size,
            args.combine_params->mux_core_range_set);

        const auto& combine_core_range_set = std::get<combine_core_range_set_return_index>(core_ret);

        std::tie(init_barrier_semaphore, final_barrier_semaphore) = add_selective_reduce_combine_barrier_semaphores(
            workload, mesh_device, combine_core_range_set, args.combine_params->optional_cross_device_semaphore);

        if (args.defer_barrier != 0) {
            // The consumer of the deferred barrier waits on this semaphore's address, so it must be the caller's.
            TT_FATAL(
                args.combine_params->optional_cross_device_semaphore.has_value(),
                "moe_compute: MOE_COMBINE_DEFER_BARRIER needs the caller's optional_cross_device_semaphore");
            const auto& combine_params = *args.combine_params;
            const auto info = moe_combine_barrier_info(
                *mesh_device,
                std::get<combine_cores_return_index>(core_ret),
                combine_params.num_token_parallel_cores,
                combine_params.num_data_parallel_cores,
                combine_params.axis,
                combine_params.num_links,
                combine_params.topology);
            std::string cores;
            for (const auto& core : info.link_sync_cores) {
                cores += (cores.empty() ? "" : " ") + core.str();
            }
            log_info(
                tt::LogOp,
                "MOE_COMBINE_BARRIER layer_id={} semaphore=0x{:x} link_sync_cores=[{}] expected_increments={}",
                args.layer_id,
                static_cast<uint32_t>(combine_params.optional_cross_device_semaphore->address()),
                cores,
                info.expected_increments);
        }
    }

    for (const auto& coord : tensor_coords.coords()) {
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord),
             build_moe_compute_program_descriptor(
                 args,
                 coord,
                 tensor_args,
                 tensor_return_value,
                 tensor_coords,
                 init_barrier_semaphore,
                 final_barrier_semaphore)});
    }
    return workload;
}

namespace {
// Kernel index of the first guest kernel per (guest hash, mesh coordinate): the op's own kernel count when the program
// was built (a cache hit reuses that program, so the guest's handles are the same).
std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t>& guest_base() {
    static std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t> m;
    return m;
}
std::mutex& guest_base_mutex() {
    static std::mutex mu;
    return mu;
}
std::tuple<uint64_t, uint32_t, uint32_t> guest_key(
    const tt::tt_metal::ProgramDescriptor& guest, const ttnn::MeshCoordinate& coord) {
    return {guest.custom_program_hash.value_or(0), coord[0], coord.dims() > 1 ? coord[1] : 0};
}

// The guest's kernels, CBs and semaphores join the op's program after the op's own (its kernel indices stay fixed). The
// guest may only use cores where the op runs no kernel and, on cores the op's CBs or semaphores also cover, only other
// ids.
void append_guest(
    tt::tt_metal::ProgramDescriptor& desc,
    const tt::tt_metal::ProgramDescriptor& guest,
    const tt::tt_metal::CoreRangeSet& op_worker_cores,
    const ttnn::MeshCoordinate& coord) {
    {
        std::lock_guard<std::mutex> lk(guest_base_mutex());
        guest_base()[guest_key(guest, coord)] = static_cast<uint32_t>(desc.kernels.size());
    }
    tt::tt_metal::CoreRangeSet op_kernel_cores = op_worker_cores;
    for (const auto& k : desc.kernels) {
        op_kernel_cores = op_kernel_cores.merge(k.core_ranges);
    }
    for (const auto& k : guest.kernels) {
        TT_FATAL(!op_kernel_cores.intersects(k.core_ranges), "moe_compute guest kernel on a core the op uses");
    }
    for (const auto& gcb : guest.cbs) {
        for (const auto& cb : desc.cbs) {
            if (!cb.core_ranges.intersects(gcb.core_ranges)) {
                continue;
            }
            for (const auto& gf : gcb.format_descriptors) {
                for (const auto& f : cb.format_descriptors) {
                    TT_FATAL(
                        gf.buffer_index != f.buffer_index,
                        "moe_compute guest CB index {} taken",
                        static_cast<uint32_t>(gf.buffer_index));
                }
            }
        }
    }
    for (const auto& gs : guest.semaphores) {
        for (const auto& sem : desc.semaphores) {
            TT_FATAL(
                !(sem.id == gs.id && sem.core_ranges.intersects(gs.core_ranges)),
                "moe_compute guest semaphore id {} taken",
                gs.id);
        }
    }
    desc.cbs.insert(desc.cbs.end(), guest.cbs.begin(), guest.cbs.end());
    desc.semaphores.insert(desc.semaphores.end(), guest.semaphores.begin(), guest.semaphores.end());
    desc.kernels.insert(desc.kernels.end(), guest.kernels.begin(), guest.kernels.end());
}

// A cache hit keeps the guest's binaries and CBs (its hash is part of the key); its runtime args (buffer addresses) are
// this call's.
void override_guest_args(
    tt::tt_metal::Program& program, const tt::tt_metal::ProgramDescriptor& guest, const ttnn::MeshCoordinate& coord) {
    tt::tt_metal::KernelHandle base = 0;
    {
        std::lock_guard<std::mutex> lk(guest_base_mutex());
        const auto it = guest_base().find(guest_key(guest, coord));
        TT_FATAL(it != guest_base().end(), "moe_compute guest: no program was built for this guest");
        base = static_cast<tt::tt_metal::KernelHandle>(it->second);
    }
    for (size_t k = 0; k < guest.kernels.size(); ++k) {
        const auto& kd = guest.kernels[k];
        const auto h = static_cast<tt::tt_metal::KernelHandle>(base + k);
        for (const auto& [core, rt] : kd.runtime_args) {
            auto& dst = tt::tt_metal::GetRuntimeArgs(program, h, core);
            TT_FATAL(dst.size() == rt.size(), "moe_compute guest kernel {}: runtime args changed size", k);
            std::copy(rt.begin(), rt.end(), dst.data());
        }
        if (!kd.common_runtime_args.empty()) {
            auto& dst = tt::tt_metal::GetCommonRuntimeArgs(program, h);
            TT_FATAL(
                dst.size() == kd.common_runtime_args.size(),
                "moe_compute guest kernel {}: common args changed size",
                k);
            std::copy(kd.common_runtime_args.begin(), kd.common_runtime_args.end(), dst.data());
        }
    }
}
}  // namespace

tt::tt_metal::ProgramDescriptor build_moe_compute_program_descriptor(
    const MoEComputeParams& args,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const MoEComputeInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& mesh_coordinates,
    const std::optional<GlobalSemaphore>& init_barrier_semaphore,
    const std::optional<GlobalSemaphore>& final_barrier_semaphore) {
    tt::tt_metal::ProgramDescriptor desc;

    // Alignment
    const auto l1_alignment = tt::tt_metal::hal::get_l1_alignment();
    const auto dram_alignment = tt::tt_metal::hal::get_dram_alignment();

    // Input tensors
    const ttnn::Tensor& tilize_input_tensor = tensor_args.tilize_input_tensor;
    const ttnn::Tensor& tilize_indices_tensor = tensor_args.tilize_expert_indices_tensor;
    const ttnn::Tensor& tilize_input_scores_tensor = tensor_args.tilize_expert_scores_tensor;
    const ttnn::Tensor& tilize_mapping_tensor = tensor_args.tilize_expert_mapping_tensor;

    const auto& tilize_input_shape = tilize_input_tensor.tensor_spec().logical_shape();
    const auto& tilize_indices_shape = tilize_indices_tensor.tensor_spec().logical_shape();
    [[maybe_unused]] const auto& tilize_input_scores_shape = tilize_input_scores_tensor.tensor_spec().logical_shape();
    const auto& tilize_mapping_shape = tilize_mapping_tensor.tensor_spec().logical_shape();

    const uint32_t tilize_input_pages = get_num_pages_st(tilize_input_tensor);
    const uint32_t tilize_indices_pages = get_num_pages_st(tilize_indices_tensor);
    const uint32_t tilize_input_scores_pages = get_num_pages_st(tilize_input_scores_tensor);
    const uint32_t tilize_mapping_pages = get_num_pages_st(tilize_mapping_tensor);

    const uint32_t tilize_input_page_size = get_page_size_st(tilize_input_tensor);
    const uint32_t tilize_indices_page_size = get_page_size_st(tilize_indices_tensor);
    [[maybe_unused]] const uint32_t tilize_input_scores_page_size = get_page_size_st(tilize_input_scores_tensor);
    const uint32_t tilize_mapping_page_size = get_page_size_st(tilize_mapping_tensor);

    const uint32_t tilize_input_aligned_page_size = get_aligned_page_size_st(tilize_input_tensor);
    const uint32_t tilize_indices_aligned_page_size = get_aligned_page_size_st(tilize_indices_tensor);
    const uint32_t tilize_input_scores_aligned_page_size = get_aligned_page_size_st(tilize_input_scores_tensor);
    const uint32_t tilize_mapping_aligned_page_size = get_aligned_page_size_st(tilize_mapping_tensor);

    [[maybe_unused]] const ttnn::Tensor& matmul_w0_w1_tensor = tensor_args.matmul_w0_w1_tensor;
    [[maybe_unused]] const ttnn::Tensor& matmul_w2_tensor = tensor_args.matmul_w2_tensor;

    // Output tensors
    TT_FATAL(tensor_return_value.size() >= 5, "Expected at least 5 output tensors, got {}", tensor_return_value.size());
    const ttnn::Tensor& tilize_per_expert_total_tokens_output_tensor = tensor_return_value[0];
    const ttnn::Tensor& tilize_expert_activation_output_tensor = tensor_return_value[1];
    const ttnn::Tensor& tilize_e_t_output_tensor = tensor_return_value[2];
    const ttnn::Tensor& tilize_output_tensor = tensor_return_value[3];
    const ttnn::Tensor& matmul_output_tensor = tensor_return_value[4];

    [[maybe_unused]] const auto& tilize_per_expert_total_tokens_output_shape =
        tilize_per_expert_total_tokens_output_tensor.tensor_spec().logical_shape();
    [[maybe_unused]] const auto& tilize_expert_activation_output_shape =
        tilize_expert_activation_output_tensor.tensor_spec().logical_shape();
    [[maybe_unused]] const auto& tilize_e_t_output_shape = tilize_e_t_output_tensor.tensor_spec().logical_shape();
    [[maybe_unused]] const auto& output_shape = tilize_output_tensor.tensor_spec().logical_shape();

    [[maybe_unused]] const uint32_t tilize_per_expert_total_tokens_output_pages =
        get_num_pages_st(tilize_per_expert_total_tokens_output_tensor);
    [[maybe_unused]] const uint32_t tilize_expert_activation_output_pages =
        get_num_pages_st(tilize_expert_activation_output_tensor);
    [[maybe_unused]] const uint32_t tilize_e_t_output_pages = get_num_pages_st(tilize_e_t_output_tensor);
    [[maybe_unused]] const uint32_t output_pages = get_num_pages_st(tilize_output_tensor);

    const uint32_t tilize_per_expert_total_tokens_output_page_size =
        get_page_size_st(tilize_per_expert_total_tokens_output_tensor);
    const uint32_t tilize_expert_activation_output_page_size = get_page_size_st(tilize_expert_activation_output_tensor);
    const uint32_t tilize_e_t_output_page_size = get_page_size_st(tilize_e_t_output_tensor);
    [[maybe_unused]] const uint32_t output_page_size = get_page_size_st(tilize_output_tensor);

    [[maybe_unused]] const uint32_t tilize_per_expert_total_tokens_output_aligned_page_size =
        get_aligned_page_size_st(tilize_per_expert_total_tokens_output_tensor);
    [[maybe_unused]] const uint32_t tilize_expert_activation_output_aligned_page_size =
        get_aligned_page_size_st(tilize_expert_activation_output_tensor);
    [[maybe_unused]] const uint32_t tilize_e_t_output_aligned_page_size =
        get_aligned_page_size_st(tilize_e_t_output_tensor);
    [[maybe_unused]] const uint32_t output_aligned_page_size = get_aligned_page_size_st(tilize_output_tensor);

    // Mesh
    auto* mesh_device = tilize_input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();
    uint32_t num_devices = mesh_view.num_devices();
    uint32_t linearized_mesh_coord = ttnn::operations::ccl::common::get_linearized_index(mesh_coordinate, mesh_view);

    // Tilize output, matmul input
    const auto tilize_output_dtype = tilize_input_tensor.dtype();
    const auto tilize_output_dataformat = tt::tt_metal::datatype_to_dataformat_converter(tilize_output_dtype);
    const uint32_t tilize_output_page_size = tt::tile_size(tilize_output_dataformat);

    // General info
    uint32_t tokens = get_num_rows_st(tilize_input_tensor);
    uint32_t hidden_size = tilize_input_shape[-1];

    // Logical experts, routed + shared (replicated experts counted as 1)
    uint32_t experts = tilize_mapping_shape[-1];
    // physical experts per device, replicated shared experts are counted per device
    uint32_t experts_per_device = tensor_args.matmul_w0_w1_tensor.logical_shape()[2];
    // MOE_COMPUTE_RC_CHOICE=1 (DSV4.1-Flash DSV41_MOE_RC_CHOICE=tilize): a mapping with one page more than the mesh has
    // devices carries a copy choice table in that page, and the tilize cores choose between an expert's home and copy
    // slots (kernels/tilize_rc_choice.hpp). Its histograms travel with the counts the tilize cores already exchange.
    const bool rc_choice =
        moe_compute_env_flag("MOE_COMPUTE_RC_CHOICE", false) && tilize_mapping_pages == num_devices + 1;
    const uint32_t rc_hist_words = rc_choice ? 32u : 0u;  // moe_rc::kHistWords
    TT_FATAL(
        !rc_choice || experts_per_device <= 32,
        "moe_compute: the copy choice drops slots by a 32-bit mask, got {} experts per device",
        experts_per_device);
    uint32_t selected_experts_k = tilize_indices_shape[-1];

    // Output/Combine input core dims, for core selection. These are top-level (lifted) so they
    // remain valid even when combine_params is nullopt (ComputeOnly mode).
    const auto combine_token_parallel_cores = args.num_token_parallel_cores;
    const auto combine_data_parallel_cores = args.num_data_parallel_cores;

    // Derived tile counts from generalized intermediate_size API (PR #43932).
    // Replaces the pre-#43932 per-(hidden_size, config_type) lookup machinery -- formula-driven now.
    const uint32_t intermediate_size = args.intermediate_size;
    const uint32_t hidden_tiles = hidden_size / 32;
    const uint32_t intermediate_tiles = intermediate_size / 32;
    const uint32_t num_shared_experts = args.num_shared_experts_per_device.value_or(0);

    // Cores
    const auto
        [tilize_cores,
         matmul_cores,
         tilize_core_range_set,
         matmul_core_range_set,
         tilize_matmul_core_range_set,
         combine_core_range_set,
         combine_matmul_core_range_set,
         all_worker_cores_range_set,
         combine_cores,
         tilize_bounding_box,
         matmul_bounding_box] =
            get_cores(
                mesh_device,
                combine_token_parallel_cores,
                combine_data_parallel_cores,
                hidden_size,
                args.bh_ring_size,
                args.combine_params.has_value() ? args.combine_params->mux_core_range_set : CoreRangeSet{});

    const uint32_t tilize_num_cores = tilize_core_range_set.num_cores();
    const uint32_t matmul_num_cores = matmul_core_range_set.num_cores();

    // FullCcl/SingleDevice build the fused combine kernels. SingleCluster builds none and dm1 writes
    // the final output itself. ComputeOnly builds none and stops at the matmul output.
    const bool combine_built = args.path == MoEComputePath::FullCcl || args.path == MoEComputePath::SingleDevice;
    const bool local_output = args.path == MoEComputePath::SingleCluster;

    // a2a_cb_pages = IN2_TILES_PER_STEP = moe_ring::a2a_exchange_tiles: the largest per-core gate/up column count
    // (at least 2) for a compact shape, else the uniform even stride (at least the W2 A2A matmul width).
    // The ring size is the live DRAM-bank count, so each ring core maps 1:1 to a DRAM bank.
    const uint32_t expected_matmul_n =
        mesh_device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::RISCV_0_default).size();
    TT_FATAL(
        matmul_num_cores == expected_matmul_n ||
            (matmul_num_cores > expected_matmul_n &&
             matmul_num_cores % expected_matmul_n == 0),  // ring of several cores per bank
        "moe_compute: expected matmul_num_cores={}, got {}",
        expected_matmul_n,
        matmul_num_cores);
    const uint32_t a2a_cb_pages = moe_ring::a2a_exchange_tiles(intermediate_tiles, matmul_num_cores);

    // Per-shape DRAM transaction size of both weight streams (moe_ring::tiles_per_txn_for_shape: 14 tiles, or 20
    // for the 2560/640 expert on the 8-bank ring), passed to the kernels as the "tiles_per_txn" compile arg.
    const uint32_t weight_tiles_per_txn =
        moe_ring::tiles_per_txn_for_shape(hidden_tiles, intermediate_tiles, args.has_bias, matmul_num_cores);
    const uint32_t weight_tiles_per_block = moe_ring::W0_W1_TXNS_PER_BLOCK * weight_tiles_per_txn;

    const uint32_t tilize_bounding_box_num_cores = tilize_bounding_box.size();
    const uint32_t matmul_bounding_box_num_cores = matmul_bounding_box.size();

    // noc_async_write_multicast / noc_semaphore_set_multicast (non-loopback) exclude the sender.
    // Matmul-targeting mcast is issued by tilize_cores[0] (drain) and, on the first chunk when
    // num_tilize_cores > 1, also by tilize_cores[tilize_num_cores / 2] (secondary mcaster).
    // All tilize kernels share one compile-time num_dests, so every sender must be consistently
    // inside or outside the matmul bounding-box rectangle (not merely bbox intersection).
    bool any_sender_inside = false;
    bool any_sender_outside = false;
    const auto check_matmul_mcast_sender = [&](const CoreCoord& sender) {
        if (matmul_bounding_box.contains(sender)) {
            any_sender_inside = true;
        } else {
            any_sender_outside = true;
        }
    };
    check_matmul_mcast_sender(tilize_cores.at(0));
    if (tilize_num_cores > 1) {
        check_matmul_mcast_sender(tilize_cores.at(tilize_num_cores / 2));
    }
    TT_FATAL(
        !(any_sender_inside && any_sender_outside),
        "moe_compute: tilize matmul mcast senders {} and {} straddle matmul bbox {} (inside vs outside); "
        "core placement must keep all senders on the same side of the rectangle",
        tilize_cores.at(0).str(),
        tilize_num_cores > 1 ? tilize_cores.at(tilize_num_cores / 2).str() : tilize_cores.at(0).str(),
        matmul_bounding_box.str());
    const uint32_t matmul_mcast_num_dests =
        any_sender_inside ? matmul_bounding_box_num_cores - 1 : matmul_bounding_box_num_cores;

    // All worker cores bounding box
    const CoreRange all_worker_cores_bounding_box = all_worker_cores_range_set.bounding_box();
    const uint32_t all_worker_cores_bounding_box_num_cores = all_worker_cores_bounding_box.size();

    // Logical mcast bounding box coordinates
    const CoreCoord tilize_mcast_start_logical = tilize_bounding_box.start_coord;
    const CoreCoord tilize_mcast_end_logical = tilize_bounding_box.end_coord;
    const CoreCoord matmul_mcast_start_logical = matmul_bounding_box.start_coord;
    const CoreCoord matmul_mcast_end_logical = matmul_bounding_box.end_coord;
    const CoreCoord all_worker_cores_mcast_start_logical = all_worker_cores_bounding_box.start_coord;
    const CoreCoord all_worker_cores_mcast_end_logical = all_worker_cores_bounding_box.end_coord;

    // Convert to physical NOC coordinates
    const CoreCoord tilize_mcast_start_physical =
        mesh_device->worker_core_from_logical_core(tilize_mcast_start_logical);
    const CoreCoord tilize_mcast_end_physical = mesh_device->worker_core_from_logical_core(tilize_mcast_end_logical);
    const CoreCoord matmul_mcast_start_physical =
        mesh_device->worker_core_from_logical_core(matmul_mcast_start_logical);
    const CoreCoord matmul_mcast_end_physical = mesh_device->worker_core_from_logical_core(matmul_mcast_end_logical);
    const CoreCoord all_worker_cores_mcast_start_physical =
        mesh_device->worker_core_from_logical_core(all_worker_cores_mcast_start_logical);
    const CoreCoord all_worker_cores_mcast_end_physical =
        mesh_device->worker_core_from_logical_core(all_worker_cores_mcast_end_logical);

    //-------------------------------------------------------------------------
    // Tilize semaphores
    //-------------------------------------------------------------------------

    // Non-drain-sync cores signal to drain-sync core that partial metadata results are ready
    auto tilize_partial_metadata_ready_semaphore_id = add_semaphore_descriptor(desc, tilize_core_range_set, INVALID);

    // Non-drain-sync cores signal to drain-sync core that partial chunk has been sent to the matmul cores.
    // Drain-sync core then signals to non-drain-sync core that they can begin sending the next chunk.
    auto tilize_chunk_ready_semaphore_id = add_semaphore_descriptor(desc, tilize_core_range_set, INVALID);

    // Since both reader and writer are using NoC1, we have the readers wait until all writers have sent their
    // chunk portion to the matmul cores before reading in another set of tokens to tilize. This frees up NoC1
    // to do the mcast, which is also a requirement for doing linked mcasts.
    auto previous_chunk_sent_semaphore_id = add_semaphore_descriptor(desc, tilize_core_range_set, INVALID);

    // For the gather phase scheme used for the first chunk
    auto initial_gather_semaphore_id = add_semaphore_descriptor(desc, tilize_core_range_set, INVALID);

    //-------------------------------------------------------------------------
    // Matmul semaphores
    //-------------------------------------------------------------------------

    // Create semaphores for ring synchronization between cores
    // Each core will have a semaphore that its predecessor will signal
    // reuse the same semaphore location for signaling combine cores that per expert data is available
    const uint32_t ring_semaphore_id = add_semaphore_descriptor(desc, matmul_core_range_set, INVALID);

    //-------------------------------------------------------------------------
    // Tilize and Matmul semaphores
    //-------------------------------------------------------------------------

    // Tilize drain-sync core signals to tilize non-drain-sync cores that final metadata results are ready
    // Tilize drain-sync core signals to matmul cores that final metadata results are ready
    auto metadata_ready_semaphore_id = add_semaphore_descriptor(desc, tilize_matmul_core_range_set, INVALID);

    // Matmul cores signal to tilize drain-sync-core that the input chunk is free to be written to
    // Tilize drain-sync-core propagates this to the tilize non-drain-sync cores
    auto matmul_chunk_available_semaphore_id = add_semaphore_descriptor(desc, tilize_matmul_core_range_set, INVALID);

    // Tilize drain-sync core signals to all matmul cores that a full chunk is ready
    auto matmul_chunk_ready_semaphore_id = add_semaphore_descriptor(desc, tilize_matmul_core_range_set, INVALID);

    //-------------------------------------------------------------------------
    // Tilize/MatMul and Combine sync semaphore
    //-------------------------------------------------------------------------

    // Tilize drain-sync core signals combine sync core (which then multicasts to the rest)
    // that metadata is ready and task splitting can proceed.
    // Allocate on the combine bounding box (not just selected cores) because the combine
    // reader kernel multicasts to the full rectangle — cores inside the bbox but outside
    // the selected set must also have a valid semaphore address to avoid L1 corruption.
    // Without combine kernels (ComputeOnly, SingleCluster) the kernel-side increment is gated off via
    // the compute_only / local_output CT args, so the semaphore is unused by anyone -- but
    // tilize_reader still calls get_semaphore() on it (a local L1 address lookup), so we still need
    // it to be allocated on at least the matmul core range set.
    const auto tilize_combine_sync_semaphore_id = add_semaphore_descriptor(
        desc, combine_built ? CoreRangeSet(combine_core_range_set.bounding_box()) : matmul_core_range_set, INVALID);

    // Matmul dm1 signals combine cores when data is written; combine writer waits on this semaphore.
    // For double buffering, combine cores will also use this semaphore to signal matmul when buffer segments are free.
    // Without combine kernels dm1 still calls get_semaphore() to look up the local L1 address, but the
    // wait/increment/set are all gated off via the compute_only / local_output CT args.
    const auto matmul_combine_sync_semaphore_id =
        add_semaphore_descriptor(desc, combine_built ? combine_matmul_core_range_set : matmul_core_range_set, INVALID);

    //-------------------------------------------------------------------------
    // Tilize work split
    //-------------------------------------------------------------------------

    // Split token subregions across tilize cores (similar to sender subtoken splitting)
    // Each tilize core handles a portion of the hidden dimension for each token
    uint32_t tilize_subtoken_bytes_aligned =
        tt::align(tt::div_up(tilize_input_aligned_page_size, tilize_num_cores), l1_alignment);
    uint32_t tilize_subtoken_units_of_work = tt::div_up(tilize_input_aligned_page_size, tilize_subtoken_bytes_aligned);

    auto
        [num_tilize_work_cores,
         all_tilize_work_cores,
         tilize_cores_work_group_1,
         tilize_cores_work_group_2,
         tilize_units_per_core_work_group_1,
         tilize_units_per_core_work_group_2] =
            tt::tt_metal::split_work_to_cores(tilize_core_range_set, tilize_subtoken_units_of_work);

    //-------------------------------------------------------------------------
    // Tilize and Matmul CBs
    //-------------------------------------------------------------------------

    /*
     * Tilize: Used as output CB of tilize operation
     * MM: Used as input CB (where tilized chunks arrive)
     * Combine: Stores output of MM, for input to combine
     */
    // MZ_FLAGS (experiment bits, default 0; 3 when MOE_COMPUTE_RING is set): bit0/1 in2 rotates once per chunk, bit2/3
    // all-gather, bit4 (16): chunks of <= 16 tokens multiply with 16x32 in0 tiles (half the MVMULs): alias CBs c_20 (of
    // c_0) and c_21 (of c_6)
    const uint32_t mz_flags_used = moe_compute_env_uint("MZ_FLAGS", matmul_num_cores > expected_matmul_n ? 3u : 0u);
    // MOE_COMPUTE_PAIR=1 (experiment, default off): the matmul cores run an expert's chunks as passes of two row tiles
    // against one weight stream. The kernels re-derive the same value (moe_ring::pair_mode_on: off for the
    // all-gather ring and for shapes whose two output row bands overflow a c_1 half), so the CBs below match them.
    const bool mz_pair_on = moe_ring::pair_mode_on(
        moe_compute_env_uint("MOE_COMPUTE_PAIR", 0u), mz_flags_used, hidden_tiles, matmul_num_cores);
    const uint32_t mz_pair_used = mz_pair_on ? 1u : 0u;
    constexpr uint32_t kSmallIn0Cb = tt::CBIndex::c_20;  // 16x32 tile view of c_0 (tilized chunk)
    constexpr uint32_t kSmallIn2Cb = tt::CBIndex::c_21;  // 16x32 tile view of c_6 (in2)
    uint32_t tilize_output_cb_id = tt::CBIndex::c_0;
    [[maybe_unused]] uint32_t cb_s2c_in_id = tt::CBIndex::c_0;
    uint32_t matmul_writer_cb_id = tt::CBIndex::c_1;

    // after determining the total number of tokens for each expert, this buffer will store the total number of
    // tokens for each expert to pass to the other kernels
    uint32_t per_expert_total_tokens_cb_id = tt::CBIndex::c_2;

    // All cores (not just Tilize and Matmul)
    const CoreRangeSet shard_cores = tilize_output_tensor.memory_config().shard_spec()->grid;
    const uint32_t shared_cb_num_pages = output_pages / shard_cores.num_cores();

    push_cb(
        desc,
        tilize_output_cb_id,
        shard_cores,
        output_page_size,
        shared_cb_num_pages,
        tt::tt_metal::datatype_to_dataformat_converter(tilize_output_tensor.dtype()),
        tilize_output_tensor.buffer());
    if ((mz_flags_used & 16u) != 0) {
        desc.cbs.back().format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(kSmallIn0Cb),
            .data_format = tt::tt_metal::datatype_to_dataformat_converter(tilize_output_tensor.dtype()),
            .page_size = output_page_size,
            .tile = tt::tt_metal::TileDescriptor(16, 32, false),
        });
    }

    // MoE output for combine uses the same buffer as input but create a new CB to manage control flow
    push_cb(
        desc,
        matmul_writer_cb_id,
        shard_cores,
        output_page_size,
        shared_cb_num_pages,
        tt::tt_metal::datatype_to_dataformat_converter(tilize_output_tensor.dtype()),
        tilize_output_tensor.buffer());

    // global tensor backed CB to communicate active tokens per expert
    // TODO(#41827): in ComputeOnly mode this CB still spans `all_worker_cores_range_set` which
    // includes (kernel-less) combine cores. Functionally OK (CB is allocated, no kernel reads it),
    // but the tilize_reader mcast at `tilize_reader.cpp` writes to a wider bounding box than needed.
    // Reduce to `tilize_matmul_core_range_set` and pass `tilize_matmul_*_mcast_*` CT args when
    // path == ComputeOnly. Deferred to a follow-up PR.
    push_cb(
        desc,
        per_expert_total_tokens_cb_id,
        all_worker_cores_range_set,
        tilize_per_expert_total_tokens_output_page_size,
        1,
        tt::tt_metal::datatype_to_dataformat_converter(tilize_per_expert_total_tokens_output_tensor.dtype()),
        tilize_per_expert_total_tokens_output_tensor.buffer());

    //-------------------------------------------------------------------------
    // Tilize CBs
    //-------------------------------------------------------------------------

    // CB for passing total_chunks from the tilize reader to the tilize compute kernel
    uint32_t total_chunks_cb_id = tt::CBIndex::c_3;
    // full indices buffer
    uint32_t indices_tensor_cb_id = tt::CBIndex::c_4;
    // full mapping buffer
    uint32_t mapping_tensor_cb_id = tt::CBIndex::c_5;
    // full scores buffer
    uint32_t scores_tensor_cb_id = tt::CBIndex::c_6;
    // Send preparation buffer [E, T] for untilize, capped by -1 to indicate no more tokens to send for this expert
    uint32_t e_t_cb_id = tt::CBIndex::c_7;
    // tilize input buffer for tokens to be tilized (row-major from reader)
    uint32_t tilize_input_cb_id = tt::CBIndex::c_8;
    // Experts activation buffer [T, 2*E + 1] each row is {token id, expert_0_activated, expert_1_activated,...,
    // expert_0_score, expert_1_score, ...} k+1 if not activated, k value in the indices tensor for that token if
    // activated
    uint32_t expert_activation_cb_id = tt::CBIndex::c_9;
    // BRISC's e_t buffer for parallel metadata processing (BRISC processes tokens/2 to tokens)
    uint32_t brisc_e_t_cb_id = tt::CBIndex::c_10;
    // BRISC's per-expert token counts to communicate to NCRISC after parallel processing
    uint32_t brisc_expert_counts_cb_id = tt::CBIndex::c_11;
    // BRISC's expert activation buffer for parallel processing
    uint32_t brisc_expert_activation_cb_id = tt::CBIndex::c_12;
    // BRISC's activated token count (single uint32_t)
    uint32_t brisc_activated_count_cb_id = tt::CBIndex::c_13;

    uint32_t remote_counts_cb_id = tt::CBIndex::c_14;

    const auto tilize_input_data_format = tt::tt_metal::datatype_to_dataformat_converter(tilize_input_tensor.dtype());
    const auto tilize_indices_data_format =
        tt::tt_metal::datatype_to_dataformat_converter(tilize_indices_tensor.dtype());
    const auto tilize_input_scores_data_format =
        tt::tt_metal::datatype_to_dataformat_converter(tilize_input_scores_tensor.dtype());
    const auto tilize_mapping_data_format =
        tt::tt_metal::datatype_to_dataformat_converter(tilize_mapping_tensor.dtype());
    const auto tilize_e_t_output_data_format =
        tt::tt_metal::datatype_to_dataformat_converter(tilize_e_t_output_tensor.dtype());

    uint32_t max_tilize_subtoken_size =
        std::max(tilize_units_per_core_work_group_1, tilize_units_per_core_work_group_2) *
        tilize_subtoken_bytes_aligned;

    constexpr uint32_t tokens_per_chunk = 32;  // Hardcoding for now, can adjust when tiny tiles support added

    // e_t buffer entry size must be 16B aligned for NOC DMA during BRISC->NCRISC merge
    push_cb(
        desc,
        e_t_cb_id,
        tilize_core_range_set,
        tilize_e_t_output_page_size,
        experts_per_device,  // number of experts on the device
        tilize_e_t_output_data_format);

    // Assume indices tensor is sharded in L1
    push_cb(
        desc,
        indices_tensor_cb_id,
        tilize_core_range_set,
        tilize_indices_aligned_page_size,
        tilize_indices_pages,  // double buffer buffer packets
        tilize_indices_data_format,
        tilize_indices_tensor.buffer());

    // Assume scores tensor is sharded in L1
    push_cb(
        desc,
        scores_tensor_cb_id,
        tilize_core_range_set,
        tilize_input_scores_aligned_page_size,
        tilize_input_scores_pages,
        tilize_input_scores_data_format,
        tilize_input_scores_tensor.buffer());

    // For each batch's tokens, we need to read the relevant experts from the mapping tensor
    // For in range (tokens) every time tokens/batch increments, read in new mapping tensor page
    push_cb(
        desc,
        mapping_tensor_cb_id,
        tilize_core_range_set,
        tilize_mapping_aligned_page_size,
        tilize_mapping_pages,
        tilize_mapping_data_format);

    // Tilize input buffer: holds subtokens for tokens_per_chunk tokens
    // Each tilize core reads its subtoken portion of incoming tokens
    // Single buffered so we don't start reading in next set of tokens
    // before previous chunk fully sent to matmul cores
    push_cb(
        desc,
        tilize_input_cb_id,
        tilize_core_range_set,
        max_tilize_subtoken_size,
        tokens_per_chunk,
        tilize_input_data_format);

    push_cb(
        desc,
        expert_activation_cb_id,
        tilize_core_range_set,
        static_cast<uint32_t>(tt::align((2 * experts_per_device + 1) * sizeof(uint32_t), l1_alignment)),
        tokens,
        tt::DataFormat::UInt32);

    // BRISC's e_t buffer for parallel metadata processing
    // BRISC processes the second half of tokens (tokens/2 to tokens)
    // Single page containing all experts' token lists, each with capacity ceil(tokens/2)
    // Uses same 16B entry alignment as main e_t buffer for NOC DMA compatibility
    push_cb(
        desc,
        brisc_e_t_cb_id,
        tilize_core_range_set,
        tt::div_up(tokens, 2) * l1_alignment * experts_per_device,  // full buffer, ceil(tokens/2) 16B entries/expert
        1,
        tt::DataFormat::UInt32);

    // BRISC's per-expert token counts to communicate to NCRISC
    // Single page containing counts for all experts
    push_cb(
        desc,
        brisc_expert_counts_cb_id,
        tilize_core_range_set,
        static_cast<uint32_t>(sizeof(uint32_t) * (experts_per_device + rc_hist_words)),  // all counts in one page
        1,
        tt::DataFormat::UInt32);

    // BRISC's expert activation buffer - same format as main expert_activation buffer
    // [token_id, k_indices[experts_per_device], scores[experts_per_device]] per activated token
    // Single page containing all activation rows (max ceil(tokens/2))
    uint32_t brisc_activation_row_size = tt::align((2 * experts_per_device + 1) * sizeof(uint32_t), l1_alignment);
    push_cb(
        desc,
        brisc_expert_activation_cb_id,
        tilize_core_range_set,
        brisc_activation_row_size * tt::div_up(tokens, 2),  // full buffer in one page
        1,
        tt::DataFormat::UInt32);

    // BRISC's activated token count (single uint32_t to communicate to NCRISC)
    push_cb(
        desc,
        brisc_activated_count_cb_id,
        tilize_core_range_set,
        static_cast<uint32_t>(sizeof(uint32_t)),
        1,
        tt::DataFormat::UInt32);

    // CB for receiving counts from non-drain tilize cores (only used on drain core)
    // Each non-drain core sends: [e_t_count_expert0, e_t_count_expert1, activated_count]
    // Layout: 3 values per core × (tilize_num_cores - 1) cores, 16B aligned per core's data
    uint32_t counts_per_remote_core = experts_per_device + 1 + rc_hist_words;  // e_t counts, activated count, hist
    uint32_t remote_counts_entry_size = tt::align(counts_per_remote_core * sizeof(uint32_t), l1_alignment);
    push_cb(
        desc,
        remote_counts_cb_id,
        tilize_core_range_set,
        remote_counts_entry_size,
        tilize_num_cores - 1,  // one entry per non-drain core
        tt::DataFormat::UInt32);

    // CB for passing total_chunks from the tilize reader to the tilize compute kernel
    // Single page holding one uint32_t value. Page size floored at l1_alignment /
    // CIRCULAR_BUFFER_COMPUTE_WORD_SIZE so the unpack LLK fifo_* fields (16 B words) are non-zero
    // when tilize_compute pops this CB.
    push_cb(
        desc,
        total_chunks_cb_id,
        tilize_core_range_set,
        non_tile_cb_page_size(tt::DataFormat::UInt32, l1_alignment),
        1,  // single page
        tt::DataFormat::UInt32);

    //-------------------------------------------------------------------------
    // Matmul CBs
    //-------------------------------------------------------------------------

    // CBs on matmul (ring) cores.  Tile counts depend on (hidden_size, intermediate_size).
    // Two reference configs for comparison:
    //   DeepSeek  — hidden=7168  intermediate=2048  (Ht=224, Nt=64,  a2a_cb_pages=6)
    //   GPT-OSS   — hidden=2880  intermediate=2880  (Ht=90,  Nt=90,  a2a_cb_pages=8)
    /*
        ----------------------------------------------------------------------------------------------------------
        | Name           | CB Index     | Dtype     | Tile? | Tiles/CB  | DS  | GPT | Remarks                    |
        ----------------------------------------------------------------------------------------------------------
        | cb_s2c_in      | CBIndex::c_0 | Float16_b | true  | (shared)  | 448 | 180 | Shared output buf          |
        | cb_r2c_w0      | CBIndex::c_3 | Bfp4_b    | true  | slots*2*t |  84 |  84 | 3 blocks W0/W1 + W2 (txn=  |
        |                |              |           |       |           |     |     | 14 tiles; 20 -> 3 x 40)    |
        | cb_c2w_rdy     | CBIndex::c_4 | Float32   | false | 1         |   — |   — | Compute->writer ready      |
        | cb_w2c_rdy     | CBIndex::c_5 | Float32   | false | 1         |   — |   — | Writer->compute ready      |
        | cb_s2c_in2     | CBIndex::c_6 | Float16_b | true  | a2a*cores |  72 |  96 | Ring A2A activation        |
        | cb_w2c_md      | CBIndex::c_7 | UInt32    | false | 2         |   — |   — | Metadata (token counts)    |
        ----------------------------------------------------------------------------------------------------------
        Non-tile CBs use page_size >= non_tile_cb_page_size(data_format, l1_alignment)
        so LLK fifo_* fields (16 B words; circular_buffer_constants.h) are non-zero on compute push/pop.
    */

    // Define the CB configuration as a tuple: name, CBIndex, DataFormat, tiles_per_cb
    // Note: cb_s2c_in and cb_c2s_out are handled separately as it is allocated on Tilize, Matmul, and Combine cores
    // MOE_COMPUTE_WSLOTS=<n> (experiment, default off): weight CB slots (blocks) instead of moe_ring::weight_cb_slots
    const uint32_t weight_cb_slots_requested =
        moe_compute_env_uint("MOE_COMPUTE_WSLOTS", moe_ring::weight_cb_slots(weight_tiles_per_txn));
    // Pair mode: at most MOE_COMPUTE_PAIR_WSLOTS (default 14) slots, to leave L1 for the row-B in2 CB (c_22); 15 left
    // the 40-layer harness 1,792 B short on the ring cores (runs/pair16b).
    const uint32_t weight_cb_slots_used =
        mz_pair_used != 0
            ? std::min<uint32_t>(weight_cb_slots_requested, moe_compute_env_uint("MOE_COMPUTE_PAIR_WSLOTS", 14u))
            : weight_cb_slots_requested;
    std::vector<std::tuple<std::string, tt::CBIndex, tt::DataFormat, bool, uint32_t>> matmul_cb_specs0 = {
        // dm0's slots of one block each (moe_ring::weight_cb_slots: 3 for 14- and 20-tile transactions);
        // whole blocks so the ring buffer wraps on a block boundary.
        {"cb_r2c_w0",
         tt::CBIndex::c_3,
         // the weight format follows the tensor (a layer may be bfp4 next to bfp8 layers); no env at call time
         tensor_args.matmul_w0_w1_tensor.dtype() == tt::tt_metal::DataType::BFLOAT8_B ? tt::DataFormat::Bfp8_b
                                                                                      : tt::DataFormat::Bfp4_b,
         true,
         weight_cb_slots_used * weight_tiles_per_block},
        {"cb_c2w_rdy", tt::CBIndex::c_4, tt::DataFormat::Float32, false, 1},
        {"cb_w2c_rdy", tt::CBIndex::c_5, tt::DataFormat::Float32, false, 1},
        {"cb_s2c_in2", tt::CBIndex::c_6, tt::DataFormat::Float16_b, true, a2a_cb_pages * matmul_num_cores},
        {"cb_w2c_md", tt::CBIndex::c_7, tt::DataFormat::UInt32, false, 2},
    };
    if (args.has_bias) {
        // c_8 is free on matmul cores (c_8 is tilize_input_cb_id on tilize cores only).
        matmul_cb_specs0.emplace_back("cb_c2c_ones_tile", tt::CBIndex::c_8, tt::DataFormat::Float16_b, true, 1);
    }

    // Create CBs
    for (const auto& [name, index, data_format, is_tile, tiles_per_cb] : matmul_cb_specs0) {
        const uint32_t bytes_per_tile =
            is_tile ? tt::tile_size(data_format) : non_tile_cb_page_size(data_format, l1_alignment);
        push_cb(desc, index, matmul_core_range_set, bytes_per_tile, tiles_per_cb, data_format);
        if (index == tt::CBIndex::c_6 && (mz_flags_used & 16u) != 0) {
            desc.cbs.back().format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(kSmallIn2Cb),
                .data_format = data_format,
                .page_size = bytes_per_tile,
                .tile = tt::tt_metal::TileDescriptor(16, 32, false),
            });
        }
    }
    if (mz_pair_used != 0) {
        // Pair mode: row tile B's in2 (cb_s2c_in2b), same spec and core range as cb_s2c_in2 (c_6). One CB on the
        // matmul core range has one L1 address on every ring core, so dm1 writes a neighbour's c_22 slots at its own
        // c_22 offsets, as it does for c_6.
        push_cb(
            desc,
            tt::CBIndex::c_22,
            matmul_core_range_set,
            tt::tile_size(tt::DataFormat::Float16_b),
            a2a_cb_pages * matmul_num_cores,
            tt::DataFormat::Float16_b);
    }

    // LOCAL_OUTPUT: dm1's per-chunk copy of the current expert's e_t entries (one 16-B entry per
    // token: word 0 token id, word 1 k slot). c_9 is free on the matmul cores (c_8 is the bias ones tile).
    constexpr uint32_t local_output_map_cb_id = tt::CBIndex::c_9;
    if (local_output) {
        // Pair mode: a 2-chunk pass fetches the entries of up to 2 * tokens_per_chunk rows.
        const uint32_t map_bytes = (mz_pair_used != 0 ? 2 : 1) * tokens_per_chunk * l1_alignment;
        push_cb(
            desc,
            local_output_map_cb_id,
            matmul_core_range_set,
            map_bytes,
            /*num_pages=*/1,
            tt::DataFormat::UInt32);
    }

    //-------------------------------------------------------------------------
    // Tilize kernels
    //-------------------------------------------------------------------------

    // For NOC 0: start = (min_x, min_y), end = (max_x, max_y)
    // For NOC 1: coordinates are swapped
    // We'll use NOC 0 by default, but pass both orderings and let the kernel handle it
    // Or we can determine the NOC here and swap if needed
    // For simplicity, we pass the NOC 0 ordering (start < end) and the kernel will use NOC 0

    // Store physical NOC coordinates of all tilize cores for cross-core communication
    // Used by drain core to read from non-drain cores, and non-drain to write to drain
    TT_FATAL(
        tilize_cores.size() >= tilize_num_cores,
        "tilize_cores ({}) must cover tilize_num_cores ({})",
        tilize_cores.size(),
        tilize_num_cores);
    std::vector<CoreCoord> tilize_cores_physical(tilize_num_cores);
    for (uint32_t i = 0; i < tilize_num_cores; i++) {
        tilize_cores_physical[i] = mesh_device->worker_core_from_logical_core(tilize_cores[i]);
    }

    // tile_width_bytes = TILE_WIDTH * element_size
    // max_tiles_per_chunk = max_tilize_subtoken_size / tile_width_bytes
    uint32_t tile_width_bytes = tt::constants::TILE_WIDTH * tilize_input_tensor.element_size();
    uint32_t max_tiles_per_local_chunk = max_tilize_subtoken_size / tile_width_bytes;

    const uint32_t primary_mcast_gather_group_num_cores = tilize_num_cores / 2;
    const uint32_t secondary_mcast_gather_group_num_cores = tilize_num_cores - primary_mcast_gather_group_num_cores;

    // Drain core is always the first tilize core (index 0)
    TT_FATAL(!tilize_cores_physical.empty(), "tilize_cores_physical must be non-empty");
    CoreCoord tilize_drain_core_physical = tilize_cores_physical[0];

    // combine_cores[0] is read below for the combine_sync NOC coords.
    TT_FATAL(!combine_cores.empty(), "combine_cores must be non-empty");
    std::vector<std::pair<std::string, uint32_t>> tilize_named_compile_time_args = {
        // CBs
        {"tilize_input_cb_id", tilize_input_cb_id},
        {"tilize_output_cb_id", tilize_output_cb_id},
        {"total_chunks_cb_id", total_chunks_cb_id},
        {"indices_tensor_cb_id", indices_tensor_cb_id},
        {"scores_tensor_cb_id", scores_tensor_cb_id},
        {"mapping_tensor_cb_id", mapping_tensor_cb_id},
        {"e_t_cb_id", e_t_cb_id},
        {"expert_activation_cb_id", expert_activation_cb_id},
        {"per_expert_total_tokens_cb_id", per_expert_total_tokens_cb_id},
        {"brisc_e_t_cb_id", brisc_e_t_cb_id},
        {"brisc_expert_counts_cb_id", brisc_expert_counts_cb_id},
        {"brisc_expert_activation_cb_id", brisc_expert_activation_cb_id},
        {"brisc_activated_count_cb_id", brisc_activated_count_cb_id},
        {"remote_counts_cb_id", remote_counts_cb_id},

        // Alignment
        {"l1_alignment", l1_alignment},
        {"dram_alignment", dram_alignment},
        {"e_t_entry_size", l1_alignment},

        // Number of pages
        {"input_pages", tilize_input_pages},
        {"indices_pages", tilize_indices_pages},
        {"mapping_pages", tilize_mapping_pages},
        {"scores_pages", tilize_input_scores_pages},
        {"shared_cb_num_pages", shared_cb_num_pages},

        // Page sizes
        {"input_page_size", tilize_input_page_size},
        {"indices_page_size", tilize_indices_page_size},
        {"mapping_page_size", tilize_mapping_page_size},
        {"per_expert_total_tokens_output_page_size", tilize_per_expert_total_tokens_output_page_size},
        {"expert_activation_output_page_size", tilize_expert_activation_output_page_size},
        {"e_t_output_page_size", tilize_e_t_output_page_size},
        {"tilize_output_page_size", tilize_output_page_size},

        // Aligned page sizes
        {"aligned_input_page_size", tilize_input_aligned_page_size},
        {"aligned_indices_page_size", tilize_indices_aligned_page_size},
        {"aligned_mapping_page_size", tilize_mapping_aligned_page_size},
        {"aligned_scores_page_size", tilize_input_scores_aligned_page_size},

        // General info
        {"tokens", tokens},
        {"hidden_size", hidden_size},
        {"remote_counts_entry_size", remote_counts_entry_size},
        {"experts", experts},
        {"experts_per_device", experts_per_device},
        {"selected_experts_k", selected_experts_k},

        // Chunk info
        {"tokens_per_chunk", tokens_per_chunk},

        // Mesh
        {"num_devices", num_devices},
        {"mesh_rows", static_cast<uint32_t>(mesh_view.num_rows())},
        {"mesh_cols", static_cast<uint32_t>(mesh_view.num_cols())},
        {"linearized_mesh_coord", linearized_mesh_coord},
        // ComputeOnly path has no combine_params, so cluster_axis() is nullopt; default to 1.
        // The CT arg is consumed by tilize_reader/tilize_writer (to derive dispatch_devices /
        // dispatch_index) — harmless on a 1x1 mesh because both axis values resolve to the same
        // dispatch_devices=1. Non-1x1 ComputeOnly callers would need cluster_axis threaded through.
        {"cluster_axis", (uint32_t)args.cluster_axis().value_or(1)},

        // Coordinates for non-drain-sync to drain-sync synchronization
        {"drain_core_noc_x", (uint32_t)tilize_drain_core_physical.x},
        {"drain_core_noc_y", (uint32_t)tilize_drain_core_physical.y},

        // Gather groups
        {"primary_mcast_gather_group_num_cores", primary_mcast_gather_group_num_cores},
        {"secondary_mcast_gather_group_num_cores", secondary_mcast_gather_group_num_cores},

        // T multicast coordinates
        {"num_tilize_cores", tilize_num_cores},

        {"tilize_mcast_start_x", (uint32_t)tilize_mcast_start_physical.x},
        {"tilize_mcast_start_y", (uint32_t)tilize_mcast_start_physical.y},
        {"tilize_mcast_end_x", (uint32_t)tilize_mcast_end_physical.x},
        {"tilize_mcast_end_y", (uint32_t)tilize_mcast_end_physical.y},
        {"tilize_bounding_box_num_cores", tilize_bounding_box_num_cores},

        // MM multicast coordinates
        {"num_matmul_cores", matmul_num_cores},

        {"matmul_mcast_start_x", (uint32_t)matmul_mcast_start_physical.x},
        {"matmul_mcast_start_y", (uint32_t)matmul_mcast_start_physical.y},
        {"matmul_mcast_end_x", (uint32_t)matmul_mcast_end_physical.x},
        {"matmul_mcast_end_y", (uint32_t)matmul_mcast_end_physical.y},
        {"matmul_bounding_box_num_cores", matmul_mcast_num_dests},

        // All worker cores multicast coordinates
        // TODO(#41827): when path == ComputeOnly, this bounding box still includes the
        // unused combine box (5..6, 0..7). Tilize_reader mcasts to kernel-less L1 there.
        // Reduce to tilize_matmul_bounding_box in that mode; deferred to a follow-up PR.
        {"all_worker_cores_mcast_start_x", (uint32_t)all_worker_cores_mcast_start_physical.x},
        {"all_worker_cores_mcast_start_y", (uint32_t)all_worker_cores_mcast_start_physical.y},
        {"all_worker_cores_mcast_end_x", (uint32_t)all_worker_cores_mcast_end_physical.x},
        {"all_worker_cores_mcast_end_y", (uint32_t)all_worker_cores_mcast_end_physical.y},
        {"all_worker_cores_bounding_box_num_cores", all_worker_cores_bounding_box_num_cores},

        // Semaphores
        {"partial_metadata_ready_semaphore_id", tilize_partial_metadata_ready_semaphore_id},
        {"metadata_ready_semaphore_id", metadata_ready_semaphore_id},
        {"matmul_chunk_available_semaphore_id", matmul_chunk_available_semaphore_id},
        {"tilize_chunk_ready_semaphore_id", tilize_chunk_ready_semaphore_id},
        {"matmul_chunk_ready_semaphore_id", matmul_chunk_ready_semaphore_id},
        {"previous_chunk_sent_semaphore_id", previous_chunk_sent_semaphore_id},
        {"initial_gather_semaphore_id", initial_gather_semaphore_id},
        // Tilize -> combine: drain core signals combine when metadata is ready.
        // In ComputeOnly mode the increment is gated off in the kernel via the compute_only CT arg.
        // combine_cores is still computed in ComputeOnly mode so combine_cores[0] is valid here.
        {"combine_sync_semaphore_id", tilize_combine_sync_semaphore_id},
        {"combine_sync_noc_x", (uint32_t)mesh_device->worker_core_from_logical_core(combine_cores[0]).x},
        {"combine_sync_noc_y", (uint32_t)mesh_device->worker_core_from_logical_core(combine_cores[0]).y},

        // Bypass selective_reduce_combine path entirely (1=skip combine semaphore inc/wait/set).
        {"compute_only", args.path == MoEComputePath::ComputeOnly ? 1u : 0u},
        // SingleCluster: no combine kernels either; the drain publishes the e_t tensor (token id + k
        // slot per entry) before releasing the matmul cores, since dm1 reads it for its output rows.
        {"local_output", local_output ? 1u : 0u},
        {"rc_choice", rc_choice ? 1u : 0u},
        {"rc_hist_words", rc_hist_words}};

    std::vector<uint32_t> tilize_compile_time_args = {};
    tt::tt_metal::TensorAccessorArgs(tilize_input_tensor.buffer()).append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_indices_tensor.buffer()).append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_input_scores_tensor.buffer()).append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_mapping_tensor.buffer()).append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_per_expert_total_tokens_output_tensor.buffer())
        .append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_expert_activation_output_tensor.buffer())
        .append_to(tilize_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(tilize_e_t_output_tensor.buffer()).append_to(tilize_compile_time_args);

    // kTilizeReaderKernelIdx, then kTilizeWriterKernelIdx.
    TT_FATAL(desc.kernels.size() == kTilizeReaderKernelIdx, "tilize reader kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/tilize_reader.cpp",
        .core_ranges = tilize_core_range_set,
        .compile_time_args = tilize_compile_time_args,
        .named_compile_time_args = tilize_named_compile_time_args,
        .opt_level = tt::tt_metal::KernelBuildOptLevel::O2,
        .config =
            tt::tt_metal::DataMovementConfigDescriptor{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
                .noc = tt::tt_metal::NOC::NOC_1,
                .noc_mode = tt::tt_metal::NOC_MODE::DM_DYNAMIC_NOC,
            },
    });

    TT_FATAL(desc.kernels.size() == kTilizeWriterKernelIdx, "tilize writer kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/tilize_writer.cpp",
        .core_ranges = tilize_core_range_set,
        .compile_time_args = tilize_compile_time_args,
        .named_compile_time_args = tilize_named_compile_time_args,
        .opt_level = tt::tt_metal::KernelBuildOptLevel::O2,
        .config =
            tt::tt_metal::DataMovementConfigDescriptor{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::NOC_1,
                .noc_mode = tt::tt_metal::NOC_MODE::DM_DYNAMIC_NOC,
            },
    });

    // Compute kernel compile-time args for tilization
    std::vector<std::pair<std::string, uint32_t>> compute_tilize_named_compile_time_args = {
        {"tilize_input_cb_id", tilize_input_cb_id},
        {"tilize_output_cb_id", tilize_output_cb_id},
        {"total_chunks_cb_id", total_chunks_cb_id},
        {"tokens_per_chunk", tokens_per_chunk},
        {"max_tiles_per_local_chunk", max_tiles_per_local_chunk},
        {"shared_cb_num_pages", shared_cb_num_pages},
    };

    // kTilizeComputeKernelIdx. Reader and writer are pushed before compute.
    TT_FATAL(desc.kernels.size() == kTilizeComputeKernelIdx, "tilize compute kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/tilize_compute.cpp",
        .core_ranges = tilize_core_range_set,
        .named_compile_time_args = std::move(compute_tilize_named_compile_time_args),
        .config = tt::tt_metal::ComputeConfigDescriptor{},
    });

    // Slots 0..6 are Buffer* bindings filled when the runtime args are emplaced.
    std::vector<uint32_t> tilize_runtime_args = {
        0u,  // 0 input
        0u,  // 1 indices
        0u,  // 2 scores
        0u,  // 3 mapping
        0u,  // 4 per-expert token counts
        0u,  // 5 expert activation
        0u,  // 6 e_t
    };

    uint32_t is_drain_tilize_core_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 7: is_drain_tilize_core
    uint32_t is_secondary_mcaster_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 8: is_secondary_mcaster

    // Initial split mcast cores
    uint32_t initial_mcast_gather_core_nox_x_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 9: initial_mcast_gather_core_nox_x
    uint32_t initial_mcast_gather_core_nox_y_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 10: initial_mcast_gather_core_nox_x

    // Add work split runtime args for tilize cores
    uint32_t global_subtoken_offset_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 11: global_subtoken_offset
    uint32_t mcast_group_subtoken_offset_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 12: group_subtoken_offset

    uint32_t mcast_group_subtoken_size_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 13: group_subtoken_size
    uint32_t subtoken_size_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 14: subtoken_size

    // Token range for parallel metadata processing across tilize cores
    uint32_t core_token_start_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 15: core_token_start
    uint32_t core_token_end_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 16: core_token_end
    uint32_t tilize_core_idx = tilize_runtime_args.size();
    tilize_runtime_args.push_back(0);  // 17: tilize_core_idx (0 = drain, 1-3 = non-drain)

    // NOC coordinates for all tilize cores (for cross-core communication)
    // Runtime args starting at index 18: [core0_noc_x, core0_noc_y, core1_noc_x, core1_noc_y, ...]
    for (uint32_t i = 0; i < tilize_num_cores; i++) {
        tilize_runtime_args.push_back((uint32_t)tilize_cores_physical[i].x);
        tilize_runtime_args.push_back((uint32_t)tilize_cores_physical[i].y);
    }

    // Boundary check for all derived-index writes into tilize_runtime_args below.
    // Highest index used is tilize_core_idx (17), so size must cover [0..17].
    TT_FATAL(
        tilize_runtime_args.size() > tilize_core_idx,
        "tilize_runtime_args size {} must exceed tilize_core_idx {}",
        tilize_runtime_args.size(),
        tilize_core_idx);

    // Calculate number of bytes per mcast_gather_group
    uint32_t primary_mcast_gather_group_subtoken_size = 0;
    uint32_t secondary_mcast_gather_group_subtoken_size = 0;
    uint32_t global_subtoken_offset = 0;
    for (uint32_t i = 0; i < tilize_num_cores; i++) {
        uint32_t subtoken_size = 0;
        if (tilize_cores_work_group_1.contains(tilize_cores[i])) {
            subtoken_size = tilize_units_per_core_work_group_1 * tilize_subtoken_bytes_aligned;
        } else if (tilize_cores_work_group_2.contains(tilize_cores[i])) {
            subtoken_size = tilize_units_per_core_work_group_2 * tilize_subtoken_bytes_aligned;
        }

        // Clamp to not exceed the total token size
        if (global_subtoken_offset + subtoken_size > tilize_input_aligned_page_size) {
            subtoken_size = tilize_input_aligned_page_size - global_subtoken_offset;
        }

        if (i < primary_mcast_gather_group_num_cores) {
            primary_mcast_gather_group_subtoken_size += subtoken_size;
        } else {
            secondary_mcast_gather_group_subtoken_size += subtoken_size;
        }

        global_subtoken_offset += subtoken_size;
    }

    // Calculate tokens per tilize core for parallel metadata processing
    uint32_t tokens_per_tilize_core = tokens / tilize_num_cores;

    // Compute kernel runtime args (separate from reader/writer)
    std::vector<uint32_t> tilize_compute_runtime_args = {0};  // [0]: tiles_per_chunk (set per-core below)

    global_subtoken_offset = 0;
    uint32_t group_subtoken_offset = 0;
    TT_FATAL(!tilize_compute_runtime_args.empty(), "tilize_compute_runtime_args must be non-empty");
    for (uint32_t i = 0; i < tilize_num_cores; i++) {
        // First tilize core is the drain tilize core (has indices/scores sharded to it)
        tilize_runtime_args[is_drain_tilize_core_idx] = (i == 0) ? 1 : 0;
        tilize_runtime_args[is_secondary_mcaster_idx] = (i == primary_mcast_gather_group_num_cores) ? 1 : 0;

        // Initial split mcast cores
        CoreCoord initial_mcast_gather_core_physical =
            i < primary_mcast_gather_group_num_cores ? tilize_cores_physical[0]
                                                     : tilize_cores_physical[primary_mcast_gather_group_num_cores];
        tilize_runtime_args[initial_mcast_gather_core_nox_x_idx] = (uint32_t)initial_mcast_gather_core_physical.x;
        tilize_runtime_args[initial_mcast_gather_core_nox_y_idx] = (uint32_t)initial_mcast_gather_core_physical.y;

        // Set work split parameters based on which group the core is in
        tilize_runtime_args[global_subtoken_offset_idx] = global_subtoken_offset;
        tilize_runtime_args[mcast_group_subtoken_offset_idx] = group_subtoken_offset;
        tilize_runtime_args[mcast_group_subtoken_size_idx] = i < primary_mcast_gather_group_num_cores
                                                                 ? primary_mcast_gather_group_subtoken_size
                                                                 : secondary_mcast_gather_group_subtoken_size;

        uint32_t subtoken_size = 0;
        if (tilize_cores_work_group_1.contains(tilize_cores[i])) {
            subtoken_size = tilize_units_per_core_work_group_1 * tilize_subtoken_bytes_aligned;
        } else if (tilize_cores_work_group_2.contains(tilize_cores[i])) {
            subtoken_size = tilize_units_per_core_work_group_2 * tilize_subtoken_bytes_aligned;
        }
        if (global_subtoken_offset + subtoken_size > tilize_input_aligned_page_size) {
            // Clamp to not exceed the total token size
            subtoken_size = tilize_input_aligned_page_size - global_subtoken_offset;
        }
        tilize_runtime_args[subtoken_size_idx] = subtoken_size;

        global_subtoken_offset += subtoken_size;
        group_subtoken_offset += subtoken_size;
        if (i == primary_mcast_gather_group_num_cores - 1) {
            group_subtoken_offset = 0;
        }

        // Set token range for this core's metadata processing
        // Each core processes a contiguous range of tokens
        uint32_t core_token_start = i * tokens_per_tilize_core;
        uint32_t core_token_end = (i == tilize_num_cores - 1) ? tokens : (i + 1) * tokens_per_tilize_core;
        tilize_runtime_args[core_token_start_idx] = core_token_start;
        tilize_runtime_args[core_token_end_idx] = core_token_end;
        tilize_runtime_args[tilize_core_idx] = i;

        // Set compute kernel runtime args
        tilize_compute_runtime_args[0] = subtoken_size / tile_width_bytes;

        tt::tt_metal::KernelDescriptor::RTArgList tilize_data_rt;
        tilize_data_rt.push_back(tilize_input_tensor.buffer());
        tilize_data_rt.push_back(tilize_indices_tensor.buffer());
        tilize_data_rt.push_back(tilize_input_scores_tensor.buffer());
        tilize_data_rt.push_back(tilize_mapping_tensor.buffer());
        tilize_data_rt.push_back(tilize_per_expert_total_tokens_output_tensor.buffer());
        tilize_data_rt.push_back(tilize_expert_activation_output_tensor.buffer());
        tilize_data_rt.push_back(tilize_e_t_output_tensor.buffer());
        tilize_data_rt.append(std::vector<uint32_t>(tilize_runtime_args.begin() + 7, tilize_runtime_args.end()));
        desc.kernels[kTilizeReaderKernelIdx].emplace_runtime_args(tilize_cores[i], tilize_data_rt);
        desc.kernels[kTilizeWriterKernelIdx].emplace_runtime_args(tilize_cores[i], tilize_data_rt);
        desc.kernels[kTilizeComputeKernelIdx].emplace_runtime_args(tilize_cores[i], {tilize_compute_runtime_args[0]});
    }

    //-------------------------------------------------------------------------
    // Matmul kernels
    //-------------------------------------------------------------------------

    // Create compile args for the program
    const auto matmul_tensors =
        std::vector<const ttnn::Tensor*>{&matmul_w0_w1_tensor, &matmul_w2_tensor, &tilize_output_tensor};

    std::vector<uint32_t> matmul_compile_time_args;
    for (const auto& tensor : matmul_tensors) {
        tt::tt_metal::TensorAccessorArgs(*tensor->buffer()).append_to(matmul_compile_time_args);
    }
    if (local_output) {
        // LOCAL_OUTPUT: dm1 reads the e_t pages and writes the final output. Accessor args follow the
        // three matmul tensors; dm0 and compute stop after those. Addresses are Buffer* bindings below.
        TT_FATAL(
            tensor_return_value.size() == 6, "path=SingleCluster expects 6 output tensors, got {}", tensor_return_value.size());
        tt::tt_metal::TensorAccessorArgs(*tilize_e_t_output_tensor.buffer()).append_to(matmul_compile_time_args);
        tt::tt_metal::TensorAccessorArgs(*tensor_return_value[5].buffer()).append_to(matmul_compile_time_args);
    }

    // parameters for writing to output shards
    const uint32_t tile_width = tilize_input_tensor.tensor_spec().tile().get_width();
    const uint32_t tile_height = tilize_input_tensor.tensor_spec().tile().get_height();
    const uint32_t output_height_shard_dim = args.output_height_shard_dim;
    const uint32_t output_shard_width_tiles = hidden_size / tile_width / combine_data_parallel_cores;
    const uint32_t token_segment_size_bytes =
        output_shard_width_tiles * tile_width * tilize_output_tensor.element_size();
    constexpr uint32_t num_source_buffers = 2;
    const auto& source_shard_shape = tilize_output_tensor.memory_config().shard_spec()->shape;
    // token_expert_row_offset is in token-segment rows. Same helper and arguments as the combine consumer.
    const auto fused_source_layout = ttnn::experimental::prim::detail::compute_fused_source_buffer_layout(
        source_shard_shape[0],
        source_shard_shape[1],
        hidden_size / combine_data_parallel_cores,
        tilize_output_tensor.mesh_buffer().aligned_size_per_bank(),
        token_segment_size_bytes,
        num_source_buffers);
    const uint32_t token_expert_row_offset = fused_source_layout.rows_per_buffer;

    // NOC_MAX_BURST_SIZE — arch-dependent, used by dm1 to split ring A2A packets
    const uint32_t noc_max_burst_bytes = (mesh_device->arch() == tt::ARCH::BLACKHOLE) ? 16384u : 8192u;

    // activation function
    const ttnn::experimental::prim::detail::MoEActivationFunction activation_type = args.activation_type;

    // num_banks: number of physical DRAM banks the HEIGHT_SHARDED weight tensor lives on.
    // Ring size equals the live bank count: 12 on WH (no DRAM-bank harvesting), 7/8 on BH.
    // Ring cores and banks are 1:1, so no cross-bank walk is needed.
    const uint32_t num_dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    // w2_pages_per_ring_core_total: number of tile-pages each ring core "owns" in the FLAT
    // layout of the HEIGHT_SHARDED W2 tensor. The flat layout is core-major (ring_core_0's
    // tiles for all (layer, expert), then ring_core_1's, etc.), so this value equals
    // total_pages / num_cores. The kernel uses it to derive the global page offset for each
    // (ring_core, layer, expert).
    //
    // W0/W1 uses the compact per-expert bank-balanced layout (moe_ring_common.h): every bank
    // holds w0_w1_bank_blocks_per_expert whole blocks per (layer, expert). dm0 derives the
    // geometry from the shape compile args; check here that the tensor was packed that way
    // (a tensor packed with the old per-core stride has a different page count).
    const uint32_t w0_w1_total_pages_buf = static_cast<uint32_t>(matmul_w0_w1_tensor.mesh_buffer().num_pages());
    const uint32_t w2_total_pages_buf = static_cast<uint32_t>(matmul_w2_tensor.mesh_buffer().num_pages());
    {
        const uint32_t w0_w1_layers = matmul_w0_w1_tensor.logical_shape()[1];
        const uint32_t w0_w1_bank_blocks = moe_ring::w0_w1_bank_blocks_per_expert(
            args.has_bias ? hidden_tiles + 1 : hidden_tiles,
            intermediate_tiles,
            matmul_num_cores,
            num_dram_banks,
            weight_tiles_per_txn);
        const uint32_t w0_w1_expected_pages =
            num_dram_banks * w0_w1_layers * experts_per_device * w0_w1_bank_blocks * weight_tiles_per_block;
        TT_FATAL(
            w0_w1_total_pages_buf == w0_w1_expected_pages,
            "moe_compute: w0_w1 tensor has {} tile pages, the compact layout for {} layers x {} experts over {} banks "
            "needs {} ({} blocks of {} tiles per bank per expert); pack it with prepare_w0_w1_tensor_for_moe_compute",
            w0_w1_total_pages_buf,
            w0_w1_layers,
            experts_per_device,
            num_dram_banks,
            w0_w1_expected_pages,
            w0_w1_bank_blocks,
            weight_tiles_per_block);
        const uint32_t w2_layers = matmul_w2_tensor.logical_shape()[1];
        const uint32_t w2_core_blocks = moe_ring::w2_core_blocks_per_expert(
            hidden_tiles,
            args.has_bias ? intermediate_tiles + 1 : intermediate_tiles,
            matmul_num_cores,
            weight_tiles_per_txn);
        const uint32_t w2_expected_pages =
            matmul_num_cores * w2_layers * experts_per_device * w2_core_blocks * weight_tiles_per_block;
        TT_FATAL(
            w2_total_pages_buf == w2_expected_pages,
            "moe_compute: w2 tensor has {} tile pages, the layout for {} layers x {} experts over {} ring cores needs "
            "{} ({} blocks of {} tiles per core per expert); pack it with prepare_w2_tensor_for_moe_compute",
            w2_total_pages_buf,
            w2_layers,
            experts_per_device,
            matmul_num_cores,
            w2_expected_pages,
            w2_core_blocks,
            weight_tiles_per_block);
    }
    TT_FATAL(
        w2_total_pages_buf % matmul_num_cores == 0,
        "moe_compute: w2 total pages ({}) not divisible by num_cores ({})",
        w2_total_pages_buf,
        matmul_num_cores);

    uint32_t shared_expert_tp_factor;
    if (args.path == MoEComputePath::ComputeOnly) {
        // concept of a shared expert doesn't hold in the compute only case.
        shared_expert_tp_factor = 1;
    } else {
        auto* mesh_device = tilize_input_tensor.device();
        const auto& mesh_shape = mesh_device->get_view().shape();
        shared_expert_tp_factor = mesh_shape[1 - args.cluster_axis().value()];
    }
    const uint32_t w2_pages_per_ring_core_total = w2_total_pages_buf / matmul_num_cores;
    std::vector<std::pair<std::string, uint32_t>> matmul_named_compile_time_args = {
        {"num_experts", experts_per_device},
        {"num_shared_experts", num_shared_experts},
        {"shared_expert_tp_factor", shared_expert_tp_factor},
        {"layer_id", args.layer_id},
        {"has_bias", args.has_bias ? 1u : 0u},
        {"num_cores", static_cast<uint32_t>(matmul_num_cores)},
        {"weight_cb_slots", weight_cb_slots_used},
        {"mz_flags", mz_flags_used},  // experiment bits (dm1.cpp / compute.cpp); with MOE_COMPUTE_RING default 3 =
                                      // rotate the in2 pieces once per chunk
        {"mz_pair", mz_pair_used},    // MOE_COMPUTE_PAIR: 2-chunk passes (moe_ring::pair_mode_on)
        {"ag_bb_x0", static_cast<uint32_t>(matmul_mcast_start_physical.x)},
        {"ag_bb_y0", static_cast<uint32_t>(matmul_mcast_start_physical.y)},
        {"ag_bb_x1", static_cast<uint32_t>(matmul_mcast_end_physical.x)},
        {"ag_bb_y1", static_cast<uint32_t>(matmul_mcast_end_physical.y)},
        {"ag_bb_dests", matmul_bounding_box_num_cores - 1},
        {"num_banks", num_dram_banks},
        {"w2_pages_per_ring_core_total", w2_pages_per_ring_core_total},
        {"activation_function", static_cast<uint32_t>(activation_type)},
        {"activation_limit_bits", std::bit_cast<uint32_t>(args.activation_limit.value_or(0.0f))},
        {"metadata_ready_semaphore_id", metadata_ready_semaphore_id},
        {"matmul_chunk_ready_semaphore_id", matmul_chunk_ready_semaphore_id},
        {"matmul_chunk_available_semaphore_id", matmul_chunk_available_semaphore_id},
        {"per_expert_total_tokens_cb_id", per_expert_total_tokens_cb_id},
        {"tokens_per_chunk", tokens_per_chunk},
        {"tilize_drain_core_noc_x", (uint32_t)tilize_drain_core_physical.x},
        {"tilize_drain_core_noc_y", (uint32_t)tilize_drain_core_physical.y},
        // NCT args for sharded output for combine
        {"combine_shard_width_tiles", output_shard_width_tiles},
        {"tile_height", tile_height},
        {"tile_width", tile_width},
        {"tile_width_size_bytes", tile_width * tt::datum_size(tilize_output_dataformat)},
        {"token_expert_row_offset", static_cast<uint32_t>(token_expert_row_offset)},
        {"height_shard_dim", output_height_shard_dim},
        {"width_shard_dim", combine_data_parallel_cores},
        {"hidden_tiles", hidden_tiles},
        {"tiles_per_txn", weight_tiles_per_txn},
        {"intermediate_tiles", intermediate_tiles},
        {"noc_max_burst_bytes", noc_max_burst_bytes},
        // Matmul -> combine: dm1 increments this on combine cores when data is written
        {"matmul_combine_sync_semaphore_id", matmul_combine_sync_semaphore_id},
        // Bypass combine signaling/wait when no combine kernels are built.
        {"compute_only", args.path == MoEComputePath::ComputeOnly ? 1u : 0u},
        // LOCAL_OUTPUT (dm1): write each token row slice straight into the final [k, T, H] output.
        {"local_output", local_output ? 1u : 0u},
        {"total_tokens", tokens},
        {"e_t_entry_size", l1_alignment},
        {"local_output_map_cb_id", local_output_map_cb_id},
    };

    // kMatmulDm0KernelIdx, kMatmulDm1KernelIdx, kMatmulComputeKernelIdx.
    TT_FATAL(desc.kernels.size() == kMatmulDm0KernelIdx, "matmul dm0 kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/dm0.cpp",
        .core_ranges = matmul_core_range_set,
        .compile_time_args = matmul_compile_time_args,
        .named_compile_time_args = matmul_named_compile_time_args,
        .config =
            tt::tt_metal::DataMovementConfigDescriptor{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
                .noc = tt::tt_metal::NOC::NOC_0,
            },
    });

    std::vector<std::pair<std::string, std::string>> dm1_defines = {
        {"OUTPUT_SHARD_CORE_MAP", serialize_physical_core_coords(combine_cores, *mesh_device)}};

    TT_FATAL(desc.kernels.size() == kMatmulDm1KernelIdx, "matmul dm1 kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/dm1.cpp",
        .core_ranges = matmul_core_range_set,
        .compile_time_args = matmul_compile_time_args,
        .named_compile_time_args = matmul_named_compile_time_args,
        .defines = std::move(dm1_defines),
        .config =
            tt::tt_metal::DataMovementConfigDescriptor{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt::tt_metal::NOC::NOC_1,
            },
    });

    TT_FATAL(desc.kernels.size() == kMatmulComputeKernelIdx, "matmul compute kernel index drifted");
    desc.kernels.push_back(tt::tt_metal::KernelDescriptor{
        .kernel_source = "ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/kernels/compute.cpp",
        .core_ranges = matmul_core_range_set,
        .compile_time_args = matmul_compile_time_args,
        .named_compile_time_args = std::move(matmul_named_compile_time_args),
        .config =
            tt::tt_metal::ComputeConfigDescriptor{
                .math_fidelity = moe_compute_env_fidelity(args.math_fidelity),
                .fp32_dest_acc_en = moe_compute_env_flag("MOE_COMPUTE_FP32_ACC", args.fp32_dest_acc_en),
                // MOE_COMPUTE_FULLSYNC=1 (experiment, default off): full-sync dest (8 fp32 tiles), the room the
                // two-row-tile pass needs; pair mode turns it on.
                .dst_full_sync_en = mz_pair_used != 0 || moe_compute_env_flag("MOE_COMPUTE_FULLSYNC", false),
                .bfp8_pack_precise = false,
                .math_approx_mode = moe_compute_env_flag("MOE_COMPUTE_APPROX", true),
            },
    });

    //-------------------------------------------------------------------------
    // ring ordering
    //-------------------------------------------------------------------------

    // Create optimal ring ordering for NOC1 to minimize traffic conflicts
    // NOC1 routes: decreasing y (top) first, then decreasing x (left)
    // Sort cores by (descending y, descending x) to create a ring that flows naturally
    std::vector<uint32_t> ring_pos2bank_id(matmul_num_cores);
    std::iota(ring_pos2bank_id.begin(), ring_pos2bank_id.end(), 0);

    // MOE_COMPUTE_RING (experiment): matmul_cores is already in ring order (grouped by DRAM bank), keep it
    const bool ring_grouped = matmul_num_cores > num_dram_banks;
    if (!ring_grouped) {
        std::sort(
            ring_pos2bank_id.begin(),
            ring_pos2bank_id.end(),
            [mesh_device, &matmul_cores](uint32_t bank_id_a, uint32_t bank_id_b) {
                const auto& pa = mesh_device->worker_core_from_logical_core(matmul_cores[bank_id_a]);
                const auto& pb = mesh_device->worker_core_from_logical_core(matmul_cores[bank_id_b]);
                if (pa.y != pb.y) {
                    return pa.y > pb.y;  // Descending y
                }
                return pa.x > pb.x;  // Descending x
            });
    }

    // Build a map where key = bank_id, value = {ring position (i), neighbor's bank_id}
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> bank2ring_pos;
    for (uint32_t ring_pos = 0; ring_pos < matmul_num_cores; ++ring_pos) {
        uint32_t this_bank = ring_pos2bank_id[ring_pos];
        uint32_t next_bank = ring_pos2bank_id[(ring_pos + 1) % matmul_num_cores];
        bank2ring_pos[this_bank] = {ring_pos, next_bank};
    }

    // MZ_FLAGS bit 2 (experiment): physical coordinates of the ring cores by ring position (all-gather by multicast +
    // semaphore incs)
    std::vector<uint32_t> ag_ring_coords(2 * matmul_num_cores, 0);
    for (uint32_t i = 0; i < matmul_num_cores; ++i) {
        const auto rp = bank2ring_pos[i].first;
        const auto phys = mesh_device->worker_core_from_logical_core(matmul_cores[i]);
        ag_ring_coords[2 * rp] = static_cast<uint32_t>(phys.x);
        ag_ring_coords[2 * rp + 1] = static_cast<uint32_t>(phys.y);
    }

    // Set the runtime arguments for the kernels
    std::vector<uint32_t> matmul_runtime_args;
    matmul_runtime_args.reserve(6 + matmul_tensors.size() + num_dram_banks);
    matmul_runtime_args.push_back(0);  // DRAM Bank ID placeholder
    matmul_runtime_args.push_back(0);  // VChannel placeholder
    // Slots 2..4 are w0_w1, w2, and tilize-output Buffer* bindings, filled at emplace.
    matmul_runtime_args.push_back(0u);
    matmul_runtime_args.push_back(0u);
    matmul_runtime_args.push_back(0u);
    // Add placeholders for neighbor physical coords and semaphore
    matmul_runtime_args.push_back(ring_semaphore_id);  // Semaphore ID
    matmul_runtime_args.push_back(0);                  // Ring core ID placeholder
    matmul_runtime_args.push_back(0);                  // Neighbor physical x
    matmul_runtime_args.push_back(0);                  // Neighbor physical y

    // Append shard_to_bank table: shard_to_bank[i] = chip bank id holding shard i.
    //
    // We query the buffer's actual page mapping (built by ttnn) to recover the precise
    // shard-index → bank-id correspondence. ttnn's `all_cores` list holds CoreCoords of
    // the form `(bank_id, 0)` for DRAM-sharded buffers; the i-th entry is the chip bank
    // holding shard `i`. Using the page mapping directly avoids depending on the C++
    // `ring_pos2bank_id` ordering, which may differ from the Python `sorted_dram_core_coords`.
    {
        const auto& mapping = matmul_w0_w1_tensor.buffer()->get_buffer_page_mapping();
        TT_FATAL(
            mapping->all_cores.size() == num_dram_banks,
            "moe_compute: w0_w1 buffer page mapping has {} cores, expected num_dram_banks={}",
            mapping->all_cores.size(),
            num_dram_banks);
        for (const auto& c : mapping->all_cores) {
            TT_FATAL(
                c.y == 0,
                "moe_compute: DRAM shard core ({}, {}) has y != 0; expected DRAM CoreCoord(bank_id, 0)",
                c.x,
                c.y);
            matmul_runtime_args.push_back(static_cast<uint32_t>(c.x));
        }
    }

    // shard_to_bank translation table: maps shard index → physical chip DRAM bank id.
    //
    // Why we need this: The Python helper builds `dram_core_range_set` from
    // `[CoreCoord(sorted_dram_core_coords[ring_pos], 0) for ring_pos in 0..num_banks-1]`,
    // where `sorted_dram_core_coords[ring_pos]` is the chip bank id whose adjacent worker
    // core is at the ring's `ring_pos`. Critically, `CoreRangeSet(list[CoreRange])` does
    // NOT call `merge_ranges()` (only the `Span<const CoreCoord>` constructor does), so
    // the ring-pos ordering is preserved across `corerange_to_cores`. ttnn HEIGHT_SHARDED
    // places shard `i` on the i-th core in that traversal order — i.e., shard `i` lands
    // on bank `sorted_dram_core_coords[i] == ring_pos2bank_id[i]`, not bank `i`.
    //
    // The kernel's bank-run loop computes `shard_idx = gp / pages_per_bank_total`. To find
    // the actual chip bank, it needs `bank = shard_to_bank[shard_idx]`. We pass this table
    // as runtime args (one entry per bank, after the 9 standard args). Ring size equals the
    // live bank count, so shard_idx and ring_pos are the same (12 on WH, 7/8 on BH).
    //
    // Sanity-check the divisibility invariants the bank-run kernel relies on. The Python
    // helper `get_weight_mem_configs` enforces matching invariants when constructing the
    // ShardSpec, so this is belt-and-braces.
    {
        const uint32_t w0_w1_total_pages = static_cast<uint32_t>(matmul_w0_w1_tensor.mesh_buffer().num_pages());
        const uint32_t w2_total_pages = static_cast<uint32_t>(matmul_w2_tensor.mesh_buffer().num_pages());
        TT_FATAL(
            w0_w1_total_pages % num_dram_banks == 0,
            "moe_compute: w0_w1 total pages ({}) must be divisible by num_banks ({})",
            w0_w1_total_pages,
            num_dram_banks);
        TT_FATAL(
            w2_total_pages % num_dram_banks == 0,
            "moe_compute: w2 total pages ({}) must be divisible by num_banks ({})",
            w2_total_pages,
            num_dram_banks);
        TT_FATAL(
            w2_total_pages % matmul_num_cores == 0,
            "moe_compute: w2 total pages ({}) must be divisible by num_cores ({})",
            w2_total_pages,
            matmul_num_cores);
    }

    // matmul cores ordered by core ID, this will be used by selective combine to direct semaphore signaling
    std::vector<CoreCoord> ring_pos2core(matmul_num_cores);
    std::vector<uint32_t> vchannels;
    vchannels.reserve(matmul_cores.size());
    uint32_t dram_bank = 0;
    for (auto core : matmul_cores) {
        uint32_t vchannel = dram_bank & 0x3;

        // Check if there is any core with the same row
        auto it = std::find_if(matmul_cores.begin(), matmul_cores.begin() + dram_bank, [&](const auto& core_prev) {
            return core_prev.y == core.y;
        });

        // If there is any core with the same row, make sure the VChannel is different
        if (it != matmul_cores.begin() + dram_bank) {
            size_t j = std::distance(matmul_cores.begin(), it);
            if (vchannel == vchannels[j]) {
                vchannel = (vchannel + 1) & 0x3;
            }
        }
        vchannels.push_back(vchannel);

        // Use the optimized ring neighbor mapping
        const auto [ring_pos, next_bank] = bank2ring_pos[dram_bank];
        const auto& next_physical = mesh_device->worker_core_from_logical_core(matmul_cores[next_bank]);

        ring_pos2core[ring_pos] = core;

        matmul_runtime_args[0] = dram_bank++;
        matmul_runtime_args[1] = vchannel;
        // matmul_runtime_args[2-4] are Buffer* bindings (w0_w1, w2, tilize output)
        // matmul_runtime_args[5] is already set to ring_semaphore_id
        matmul_runtime_args[6] = ring_pos;
        matmul_runtime_args[7] = static_cast<uint32_t>(next_physical.x);
        matmul_runtime_args[8] = static_cast<uint32_t>(next_physical.y);

        tt::tt_metal::KernelDescriptor::RTArgList matmul_rt;
        matmul_rt.push_back(matmul_runtime_args[0]);
        matmul_rt.push_back(matmul_runtime_args[1]);
        matmul_rt.push_back(matmul_w0_w1_tensor.buffer());
        matmul_rt.push_back(matmul_w2_tensor.buffer());
        matmul_rt.push_back(tilize_output_tensor.buffer());
        matmul_rt.append(std::vector<uint32_t>(matmul_runtime_args.begin() + 5, matmul_runtime_args.end()));
        if (local_output) {
            // Final output and e_t addresses trail the bank table. Buffer* bindings are patched on a cache hit.
            matmul_rt.push_back(tensor_return_value[5].buffer());
            matmul_rt.push_back(tilize_e_t_output_tensor.buffer());
        }
        // MZ_FLAGS bit 2 (experiment, all-gather by multicast): physical coordinates of every ring position, trailing
        matmul_rt.append(ag_ring_coords);
        desc.kernels[kMatmulDm0KernelIdx].emplace_runtime_args(core, matmul_rt);
        desc.kernels[kMatmulDm1KernelIdx].emplace_runtime_args(core, matmul_rt);
        desc.kernels[kMatmulComputeKernelIdx].emplace_runtime_args(core, matmul_rt);

        log_debug(tt::LogOp, "{} -> DRAM {} -> ring pos {}", core.str(), dram_bank, ring_pos);
    }

    //-------------------------------------------------------------------------
    // Combine stage
    //-------------------------------------------------------------------------

    if (combine_built) {
        // combine_params validity, num_links, and axis range are all checked in
        // validate_on_program_cache_miss. Barrier semaphores are an internal contract
        // between create_workload_descriptor (caller) and this per-coord build, so checked here.
        // FullCcl owns real GlobalSemaphores; SingleDevice has none (writer compiles them out).
        if (args.path == MoEComputePath::FullCcl) {
            TT_FATAL(init_barrier_semaphore.has_value(), "init_barrier_semaphore must be set when path is FullCcl");
            TT_FATAL(final_barrier_semaphore.has_value(), "final_barrier_semaphore must be set when path is FullCcl");
        } else {
            TT_FATAL(args.path == MoEComputePath::SingleDevice, "Unexpected path in combine branch");
            TT_FATAL(!init_barrier_semaphore.has_value(), "init_barrier_semaphore must be nullopt for SingleDevice");
            TT_FATAL(!final_barrier_semaphore.has_value(), "final_barrier_semaphore must be nullopt for SingleDevice");
        }

        TT_FATAL(
            tensor_return_value.size() == 6,
            "path=FullCcl/SingleDevice expects 6 output tensors, got {}",
            tensor_return_value.size());
        ttnn::Tensor& output_tensor = tensor_return_value[5];

        auto combine_params = *args.combine_params;
        combine_params.worker_cores = combine_cores;
        // The combine writes its primary result to `output_tensor` (slot 5, allocated by
        // compute_output_specs). `optional_output_tensor` is a separate user-supplied sink
        // exposed via the op's MoEComputeInputs.optional_output_tensor field.
        ttnn::experimental::prim::SelectiveReduceCombineTensors combine_tensor_args{
            .dense_input_tensor = matmul_output_tensor,
            .dense_activations_tensor = tilize_expert_activation_output_tensor,
            .dense_token_maps_tensor = tilize_e_t_output_tensor,
            .dense_token_counts_tensor = tilize_per_expert_total_tokens_output_tensor,
            .optional_output_tensor = tensor_args.optional_output_tensor};

        // Each combine column (width shard) is fed by the ring cores whose w2 width slice
        // [w2_offset, w2_offset + w2_tiles) overlaps it. The ring size (12 on WH, 7/8 on BH) need
        // not be a multiple of the column count, so a ring core may feed more than one column.
        // Must match dm1's combine_col_begin / combine_col_end.
        std::vector<std::vector<CoreCoord>> compute_cores_by_combine_column(combine_data_parallel_cores);
        uint32_t w2_offset_tiles = 0;
        for (uint32_t ring_pos = 0; ring_pos < matmul_num_cores; ++ring_pos) {
            const uint32_t w2_tiles =
                moe_ring::w2_shard_tiles(hidden_tiles, ring_pos, intermediate_tiles, matmul_num_cores);
            const uint32_t col_begin = moe_ring::w2_combine_col_begin(w2_offset_tiles, output_shard_width_tiles);
            const uint32_t col_end = moe_ring::w2_combine_col_end(w2_offset_tiles, w2_tiles, output_shard_width_tiles);
            for (uint32_t col = col_begin; col < col_end; ++col) {
                compute_cores_by_combine_column.at(col).push_back(ring_pos2core[ring_pos]);
            }
            w2_offset_tiles += w2_tiles;
        }
        TT_FATAL(
            w2_offset_tiles == hidden_tiles,
            "moe_compute: w2 width slices cover {} tiles, expected hidden_tiles {}",
            w2_offset_tiles,
            hidden_tiles);
        // Writer is the kernel after the combine reader. Mux kernels, on FullCcl, follow it.
        const uint32_t combine_writer_kernel_idx = append_selective_reduce_combine_to_descriptor(
            desc,
            combine_params,
            mesh_coordinate,
            mesh_coordinates.coords(),
            combine_tensor_args,
            output_tensor,
            init_barrier_semaphore,
            final_barrier_semaphore,
            tilize_combine_sync_semaphore_id,
            matmul_combine_sync_semaphore_id,
            compute_cores_by_combine_column);
        TT_FATAL(
            combine_writer_kernel_idx == kCombineWriterKernelIdx,
            "combine writer kernel index drifted: writer {}, expected {}",
            combine_writer_kernel_idx,
            kCombineWriterKernelIdx);
        if (args.defer_barrier != 0 && args.path == MoEComputePath::FullCcl) {
            desc.kernels[combine_writer_kernel_idx].defines.emplace_back("COMBINE_DEFER_FINAL_BARRIER", "1");
        }
        if (args.path == MoEComputePath::SingleDevice) {
            TT_FATAL(
                desc.kernels.size() == combine_writer_kernel_idx + 1,
                "SingleDevice combine must end at the writer, size {} writer {}",
                desc.kernels.size(),
                combine_writer_kernel_idx);
        }
    }

    if (args.guest_id != 0) {
        append_guest(desc, guest_program(args.guest_id), all_worker_cores_range_set, mesh_coordinate);
    }
    return desc;
}

void MoEComputeMeshWorkloadFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const MoEComputeParams& args,
    const MoEComputeInputs& /*tensor_args*/,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& coord) {
    if (const uint32_t mode = moe_mux_l1_check_mode(); mode != 0 && args.path == MoEComputePath::FullCcl &&
                                                       !tensor_return_value.empty() &&
                                                       tensor_return_value.front().device() != nullptr) {
        const auto lowest = tensor_return_value.front().device()->lowest_occupied_compute_l1_address();
        const size_t map_end = moe_mux_last_map_end().load();
        if (lowest.has_value() && map_end != 0 && *lowest < map_end) {
            if (mode >= 2) {
                TT_FATAL(
                    false,
                    "moe_compute combine fabric-mux L1 map [.., {}) overlaps live L1 (lowest occupied {}): persistent "
                    "L1 "
                    "grew after the program build (RESULT_B39 hazard); set TT_MOE_MUX_L1_FIT_Q to rebuild on growth",
                    map_end,
                    *lowest);
            }
            log_error(
                tt::LogOp,
                "moe_compute combine fabric-mux L1 map end {} > lowest occupied L1 {}: mux map overrun hazard",
                map_end,
                *lowest);
        }
    }
    if (args.guest_id != 0) {
        TT_FATAL(coord.has_value(), "moe_compute guest: the override needs the mesh coordinate");
        override_guest_args(program, guest_program(args.guest_id), *coord);
    }
    // Buffer addresses are bindings. Only the caller-owned cross-device semaphore address can move.
    if (args.path != MoEComputePath::FullCcl || !args.combine_params.has_value() ||
        !args.combine_params->optional_cross_device_semaphore.has_value()) {
        return;
    }
    override_cross_device_semaphore_arg(
        program,
        kCombineWriterKernelIdx,
        kCombineWriterCrossDeviceSemaphoreArgIdx,
        *args.combine_params->optional_cross_device_semaphore);
}

}  // namespace ttnn::experimental::prim
