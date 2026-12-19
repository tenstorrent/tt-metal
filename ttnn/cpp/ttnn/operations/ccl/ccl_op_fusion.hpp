// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <optional>
#include <string>
#include <variant>
#include <initializer_list>
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <ttnn/tensor/tensor.hpp>

namespace ttnn::experimental::ccl {

struct CoreSemPair {
    tt::tt_metal::CoreCoord core = {0, 0};
    uint32_t sem_id = 0;

    CoreSemPair() = default;
    CoreSemPair(tt::tt_metal::CoreCoord core, uint32_t sem_id) : core(core), sem_id(sem_id) {}
};

enum class FusedOpSignalerMode {
    // When signaling the fused op, only one core is signaled
    // when a tensor slice is ready to be processed by the fused op
    SINGLE,
    // When signaling the fused op, all the cores of the fused op are signaled
    // when a tensor slice is ready to be processed by the fused op
    MULTI
};

struct AllGatherFusedOpSignaler {
    uint32_t num_fused_op_cores_to_signal = 0;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    std::vector<uint32_t> fused_op_receiver_signal_semaphores;
    FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI;

    /* All Gather specific */
    std::vector<tt::tt_metal::CoreCoord> all_gather_worker_cores_noc;
    uint32_t all_gather_worker_sync_semaphore = 0;

    bool initialized_fused_op = false;
    bool initialized_all_gather = false;

    AllGatherFusedOpSignaler() = default;

    void init_fused_op(
        const std::vector<tt::tt_metal::CoreCoord>& fused_op_receiver_cores_noc,
        const std::vector<uint32_t>& fused_op_receiver_signal_semaphores,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    void init_all_gather(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,

        const tt::tt_metal::CoreRangeSet& all_gather_workers,
        std::vector<tt::tt_metal::CoreCoord>& all_gather_worker_cores);
    // ProgramDescriptor form of init_all_gather: the worker sync semaphore becomes a SemaphoreDescriptor in `desc`.
    void init_all_gather(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRangeSet& all_gather_workers,
        std::vector<tt::tt_metal::CoreCoord>& all_gather_worker_cores);

    void push_all_gather_fused_op_rt_args(
        std::vector<uint32_t>& out_rt_args,

        uint32_t num_workers_to_sync,
        uint32_t curr_worker_index,
        uint32_t all_gather_direction);
};

struct StridedAllGatherFusedOpSignaler {
    uint32_t num_fused_op_cores_to_signal = 0;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    std::vector<uint32_t> fused_op_receiver_signal_semaphores;
    FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI;

    /* All Gather specific */
    std::vector<tt::tt_metal::CoreCoord> all_gather_worker_cores_noc;
    uint32_t all_gather_worker_sync_semaphore = 0;

    bool initialized_fused_op = false;
    bool initialized_all_gather = false;

    StridedAllGatherFusedOpSignaler() = default;

    void init_fused_op(
        const std::vector<tt::tt_metal::CoreCoord>& fused_op_receiver_cores_noc,
        const std::vector<uint32_t>& fused_op_receiver_signal_semaphores,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    void init_all_gather(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,

        const tt::tt_metal::CoreRangeSet& all_gather_workers,
        std::vector<tt::tt_metal::CoreCoord>& all_gather_worker_cores);

    void init_all_gather(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRangeSet& all_gather_workers,
        const std::vector<tt::tt_metal::CoreCoord>& all_gather_worker_cores);

    void push_all_gather_fused_op_rt_args(
        std::vector<uint32_t>& out_rt_args,

        uint32_t num_workers_to_sync,
        uint32_t curr_worker_index,
        uint32_t signal_sem_index);
};

// Used to propagate semaphore information from matmul to reduce scatter in matmul_reduce_scatter op
struct ReduceScatterFusedOpSignaler {
    uint32_t num_fused_op_cores_to_signal = 1;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    std::vector<uint32_t> fused_op_receiver_signal_semaphores;
    FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::SINGLE;
    // The producer signals once per (ring step, batch) instead of once per batch: the ring kernels make one traversal
    // with every batch inside each step, and the reader waits for signal i * B + b before step i of batch b.
    bool step_signals = false;
    // With step_signals: the producer hands the input over in input_staging (an L1 interleaved buffer of tile pages)
    // instead of the input tensor, which the ring kernels then do not read. Group g = (step i, batch b), g = i * B + b,
    // sits in buffer g % staging_buffers of staging_group_pages pages: the slice the direction-1 workers read at
    // step i (direction 1: the slice index decreasing), then from page staging_group_pages / 2 the other direction's
    // (none at the first and last step, where both directions read one slice). After its last read of group g each
    // ring reader r writes g + 1 to word 0 of bytes [16 r, 16 r + 16) of page staging_progress_page (a buffer is free
    // again once every reader is past its group). Needs one channel per batch and whole rows of tiles per slice.
    std::optional<ttnn::Tensor> input_staging;
    uint32_t staging_buffers = 0;
    uint32_t staging_group_pages = 0;
    uint32_t staging_progress_page = 0;

    bool initialized_reduce_scatter = false;
    bool initialized_fused_op = false;

    void init_reduce_scatter(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal);
    void init_reduce_scatter(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRangeSet& core_range_to_signal);

    void init_fused_op();

    void push_reduce_scatter_fused_op_rt_args(std::vector<uint32_t>& out_rt_args);
};

uint32_t add_semaphore_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const tt::tt_metal::CoreRangeSet& cores,
    uint32_t initial_value = 0,
    tt::CoreType core_type = tt::CoreType::WORKER);
size_t add_kernel_descriptor(
    tt::tt_metal::ProgramDescriptor& desc,
    const std::string& kernel_source,
    const tt::tt_metal::CoreRangeSet& cores,
    const std::variant<tt::tt_metal::DataMovementConfig, tt::tt_metal::ComputeConfig>& config);

// The slots in `buffer_slots` become buffer bindings; their values in `args` are placeholders.
void emplace_runtime_args_with_buffers(
    tt::tt_metal::KernelDescriptor& kernel,
    const tt::tt_metal::CoreCoord& core,
    const std::vector<uint32_t>& args,
    std::initializer_list<std::pair<size_t, tt::tt_metal::Buffer*>> buffer_slots);
void set_runtime_arg_on_all_cores(
    tt::tt_metal::Program& program, tt::tt_metal::KernelHandle kernel, size_t slot, uint32_t value);
tt::tt_metal::CBDescriptor make_cb_descriptor(
    const tt::tt_metal::CircularBufferConfig& config,
    const tt::tt_metal::CoreRangeSet& cores,
    const tt::tt_metal::MeshTensor* tensor = nullptr,
    tt::tt_metal::Buffer* buffer = nullptr,
    const tt::tt_metal::experimental::GlobalCircularBuffer* global_cb = nullptr);

enum class MatmulFusedOpSignalerType {
    ALL_GATHER,
    REDUCE_SCATTER,
    EMPTY,
    LLAMA_REDUCE_SCATTER,
    LLAMA_ALL_GATHER,
};

// Used to propagate semaphore information from matmul to all_gather or reduce_scatter
struct MatmulFusedOpSignaler {
    MatmulFusedOpSignalerType fused_op_type = MatmulFusedOpSignalerType::EMPTY;

    /* Matmul info for All Gather */
    uint32_t num_fused_op_cores_to_signal = 0;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    std::vector<uint32_t> fused_op_receiver_signal_semaphores;  // [dir0, dir1]
    FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI;

    /* All Gather specs */
    uint32_t num_transfers = 0;
    uint32_t ring_size = 0;
    uint32_t start_ring_index = 0;
    uint32_t tensor_slice_shape_width = 0;
    uint32_t output_page_offset = 0;
    uint32_t last_output_page_offset = 0;
    bool is_clockwise_dir = true;
    uint32_t weight_output_page_offset = 0;

    /* Matmul info for Reduce Scatter */
    std::vector<tt::tt_metal::CoreCoord> matmul_worker_cores_noc;
    std::vector<tt::tt_metal::CoreCoord> matmul_worker_cores;
    uint32_t matmul_worker_sync_semaphore = 0;

    /* Info for Llama Reduce Scatter*/
    uint32_t matmul_privilaged_semaphore = 0;
    uint32_t rs_semaphore = 0;
    uint32_t matmul_semaphore_target = 0;
    tt::tt_metal::CoreRangeSet rs_cores;
    tt::tt_metal::CoreCoord privilaged_core;
    tt::tt_metal::CoreCoord privilaged_core_physical;

    /* Info for Llama All Gather*/
    uint32_t start_cb_index = 0;

    bool initialized_all_gather = false;
    bool initialized_reduce_scatter = false;
    bool initialized_llama_reduce_scatter_part1 = false;
    bool initialized_llama_reduce_scatter = false;
    bool initialized_fused_op = false;
    bool initialized_llama_all_gather = false;

    MatmulFusedOpSignaler(MatmulFusedOpSignalerType signaler_type) : fused_op_type(signaler_type) {}

    void init_all_gather(
        uint32_t num_transfers,
        uint32_t ring_size,
        uint32_t start_ring_index,
        uint32_t tensor_slice_shape_width,
        uint32_t output_page_offset,
        bool is_clockwise_direction,

        uint32_t weight_output_page_offset);

    void init_llama_all_gather(
        uint32_t num_transfers,
        uint32_t ring_size,
        uint32_t start_ring_index,
        uint32_t tensor_slice_shape_width,
        uint32_t output_page_offset,
        uint32_t weight_output_page_offset,
        uint32_t start_cb_index);

    void init_reduce_scatter(
        const std::vector<tt::tt_metal::CoreCoord>& fused_op_receiver_cores_noc,
        const std::vector<uint32_t>& fused_op_receiver_signal_semaphores,
        FusedOpSignalerMode fused_op_signaler_mode);

    void init_llama_rs_cores_rs(const tt::tt_metal::CoreRangeSet& rs_cores, tt::tt_metal::Program& program);
    void init_llama_rs_cores_mm(
        const tt::tt_metal::CoreRangeSet& matmul_cores,
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        int privilaged_index = 0);
    void init_llama_rs_cores_rs(const tt::tt_metal::CoreRangeSet& rs_cores, tt::tt_metal::ProgramDescriptor& desc);
    void init_llama_rs_cores_mm(
        const tt::tt_metal::CoreRangeSet& matmul_cores,
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        int privilaged_index = 0);
    // Get the rt values
    // Write the semaphore ID
    void push_llama_rs_rt_args_for_rs(std::vector<uint32_t>& out_rt_args) const;
    // Privileged core xy + its semaphore id, then is_privileged. If privileged: target value, rs semaphore id,
    // number of RS core rectangles, then per rectangle: noc start xy, noc end xy, num cores.
    // First core to run this is the privileged core
    void push_llama_rs_rt_args_for_mm(
        std::vector<uint32_t>& out_rt_args,
        tt::tt_metal::CoreCoord current_core,
        tt::tt_metal::NOC writer_noc,
        const tt::tt_metal::distributed::MeshDevice* device) const;

    void init_fused_op(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRange& matmul_workers,
        const std::vector<tt::tt_metal::CoreCoord>& matmul_worker_cores);

    void init_fused_op(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    // ProgramDescriptor forms of the two init_fused_op overloads above: the semaphores they create become
    // SemaphoreDescriptors in `desc` (ids free on every core they cover); everything else is identical.
    void init_fused_op(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRange& matmul_workers,
        const std::vector<tt::tt_metal::CoreCoord>& matmul_worker_cores);
    void init_fused_op(
        tt::tt_metal::ProgramDescriptor& desc,
        const tt::tt_metal::distributed::MeshDevice* device,
        const tt::tt_metal::CoreRangeSet& core_range_to_signal,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    bool is_all_gather() const;
    bool is_reduce_scatter() const;
    bool is_llama_reduce_scatter() const;
    bool is_llama_all_gather() const;

    void push_matmul_fused_op_rt_args(
        std::vector<uint32_t>& out_rt_args, uint32_t curr_worker_in0_idx, uint32_t curr_worker_in1_idx);
    void push_matmul_fused_op_rt_args(std::vector<uint32_t>& out_rt_args, bool use_in1_offset);
};

// Used to propagate semaphore information from matmul to all_gather or reduce_scatter
struct MinimalMatmulFusedOpSignaler {
    /* Matmul info for All Gather */
    uint32_t num_fused_op_cores_to_signal = 0;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    // Semaphore layout: [backward_0..backward_{N-1}, forward_0..forward_{N-1}, self], where N = num_ag_workers
    std::vector<uint32_t> fused_op_receiver_signal_semaphores;
    FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI;

    // Number of all-gather workers per direction that will independently signal the matmul
    uint32_t num_ag_workers = 1;

    /* All Gather specs */
    uint32_t ring_size = 0;
    uint32_t start_ring_index = 0;
    uint32_t input_tensor_Wt = 0;
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Ring;
    bool read_local_slice_from_input = false;
    std::optional<ttnn::Tensor> ag_input;

    bool initialized_all_gather = false;
    bool initialized_fused_op = false;

    MinimalMatmulFusedOpSignaler() = default;

    void init_all_gather(
        uint32_t ring_size,
        uint32_t start_ring_index,
        uint32_t input_tensor_Wt,
        tt::tt_fabric::Topology topology,
        bool read_local_slice_from_input,
        const std::optional<const ttnn::Tensor>& ag_input);

    void init_fused_op(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    void init_fused_op(
        tt::tt_metal::ProgramDescriptor& program,
        const tt::tt_metal::IDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal,
        FusedOpSignalerMode fused_op_signaler_mode = FusedOpSignalerMode::MULTI);

    void push_matmul_fused_op_rt_args(
        std::vector<uint32_t>& out_rt_args, uint32_t k_num_blocks, uint32_t k_block_tiles);
};

// Used to propagate semaphore information from strided reduce scatter to matmul
// when matmul is the first operation in the fusion pipeline.
// The strided_reduce_scatter program factory populates this with:
//   - NOC coordinates of its reader cores
//   - A semaphore ID that the matmul master will increment
// The matmul program factory later reads this to configure its OpSignaler
// so the matmul master knows which cores and semaphore to signal.
struct StridedReduceScatterFusedOpSignaler {
    uint32_t num_fused_op_cores_to_signal = 0;
    std::vector<tt::tt_metal::CoreCoord> fused_op_receiver_cores_noc;
    uint32_t fused_op_receiver_signal_semaphore = 0;
    // Per-core signaling: L1 base address (identical on every RS worker core) of the per-MM-core progress counter
    uint32_t mm_progress_counters_addr = 0;
    // Descriptor path binds this buffer; mm_progress_counters_addr is the legacy recorded value.
    tt::tt_metal::Buffer* mm_progress_counters_buffer = nullptr;
    // Rolling-window return path (MM output held in L1 as only mm_window_blocks M blocks per core).
    // Set by the RS program factory, consumed by the matmul factory: L1 base address (identical on
    // every MM core) of that core's per-RS-reader credit counters, and how many readers there are.
    // mm_window_blocks == 0 means no window, and the other two are unused.
    uint32_t rs_credit_counters_addr = 0;
    tt::tt_metal::Buffer* rs_credit_counters_buffer = nullptr;
    uint32_t num_rs_readers = 0;
    uint32_t mm_window_blocks = 0;

    bool initialized = false;

    StridedReduceScatterFusedOpSignaler() = default;

    void init_strided_reduce_scatter(
        tt::tt_metal::Program& program,
        const tt::tt_metal::distributed::MeshDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal);

    void init_strided_reduce_scatter(
        tt::tt_metal::ProgramDescriptor& program,
        const tt::tt_metal::IDevice* device,
        const std::variant<tt::tt_metal::CoreRange, tt::tt_metal::CoreRangeSet>& core_range_to_signal);

    void push_strided_reduce_scatter_fused_op_rt_args(std::vector<uint32_t>& out_rt_args) const;
};

}  // namespace ttnn::experimental::ccl
