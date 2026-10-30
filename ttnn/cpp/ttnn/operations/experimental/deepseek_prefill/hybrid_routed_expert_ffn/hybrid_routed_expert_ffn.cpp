// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "hybrid_routed_expert_ffn.hpp"

#include "device/hybrid_routed_expert_ffn_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <algorithm>

#include <tt-metalium/mesh/allocator.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::hybrid_routed_expert_ffn {

namespace {

uint32_t semaphore_addr(const std::optional<GlobalSemaphore>& sem) {
    return sem.has_value() ? static_cast<uint32_t>(sem->address()) : 0u;
}

std::vector<uint32_t> semaphore_addrs(const std::vector<GlobalSemaphore>& sems) {
    std::vector<uint32_t> addrs;
    addrs.reserve(sems.size());
    for (const auto& sem : sems) {
        addrs.push_back(static_cast<uint32_t>(sem.address()));
    }
    return addrs;
}

}  // namespace

ttnn::Tensor hybrid_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gate_projs,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    uint32_t max_dispatched_tokens_per_expert,
    uint32_t hybrid_token_threshold,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<std::vector<ttnn::Tensor>>& gate_biases,
    const std::optional<std::vector<ttnn::Tensor>>& up_biases,
    const std::optional<std::vector<ttnn::Tensor>>& down_biases,
    const std::optional<ttnn::Tensor>& dispatched_metadata,
    const std::optional<ttnn::Tensor>& expert_offsets,
    const std::optional<ttnn::Tensor>& replicated_global_expert_idx_table,
    uint32_t combine_axis,
    uint32_t combine_num_links,
    uint32_t num_experts_per_tok,
    uint32_t seq_len_per_chip,
    const std::optional<GlobalSemaphore>& fwd_arrived_semaphore,
    const std::optional<GlobalSemaphore>& final_arrived_semaphore,
    const std::optional<GlobalSemaphore>& expert_go_semaphore,
    const std::optional<ttnn::Tensor>& forwarding_buffer,
    const std::vector<GlobalSemaphore>& channel_semaphores,
    const std::optional<ttnn::Tensor>& weight_address_table,
    const std::optional<uint32_t>& combine_fwd_vc_pages) {
    TT_FATAL(
        gate_projs.size() == up_projs.size() && gate_projs.size() == down_projs.size(),
        "gate/up/down projection lists must have the same length (got {}, {}, {})",
        gate_projs.size(),
        up_projs.size(),
        down_projs.size());
    const uint32_t experts_per_chip = static_cast<uint32_t>(gate_projs.size());
    TT_FATAL(experts_per_chip > 0, "Need at least one expert per chip");

    const int bias_lists = static_cast<int>(gate_biases.has_value()) + static_cast<int>(up_biases.has_value()) +
                           static_cast<int>(down_biases.has_value());
    TT_FATAL(
        bias_lists == 0 || bias_lists == 3,
        "gate/up/down bias lists must all be provided together or all omitted (got {} of 3)",
        bias_lists);
    const bool has_bias = bias_lists == 3;
    if (has_bias) {
        TT_FATAL(
            gate_biases->size() == experts_per_chip && up_biases->size() == experts_per_chip &&
                down_biases->size() == experts_per_chip,
            "bias lists must have one entry per local expert ({}), got ({}, {}, {})",
            experts_per_chip,
            gate_biases->size(),
            up_biases->size(),
            down_biases->size());
    }

    // A count can never exceed the expert's own region, so a threshold at or above the allocated
    // rows would leave the unified half an empty band -- the merged op would read the counts and
    // skip every expert. Reject it rather than silently compute nothing.
    TT_FATAL(
        hybrid_token_threshold < max_dispatched_tokens_per_expert,
        "hybrid_token_threshold ({}) must be below max_dispatched_tokens_per_expert ({}), otherwise no expert "
        "reaches the unified half",
        hybrid_token_threshold,
        max_dispatched_tokens_per_expert);

    const uint32_t m_tiles = (max_dispatched_tokens_per_expert + 31) / 32;

    // Output strategy, and the one place the two halves disagree about aliasing.
    //
    // The fused half refuses to write into its own activations -- its readers can overlap the
    // output writeback -- so whenever it runs, output must be a buffer distinct from x and both
    // halves read the pristine x. Aliasing output onto x, which is what the unified half's own
    // entry point does on the TILE path, is that half's convention and not a kernel requirement:
    // x and out are separate accessors. Keeping them separate is what makes this ONE dispatch on
    // every path -- seeding a distinct output with a copy of x would take a second program.
    const bool x_is_row_major = dispatched_buffer.layout() == tt::tt_metal::Layout::ROW_MAJOR;
    const bool fused_half_runs = hybrid_token_threshold > 0;
    const bool overlap_combine = dispatched_metadata.has_value();
    ttnn::Tensor output = dispatched_buffer;
    // Overlapped, combine's untilizers take the bfloat8_b tiles the row-major path writes, the same handoff the
    // two ops make back to back; a TILE x would be written back in place, where combine could not tell which
    // rows are already output.
    TT_FATAL(
        !overlap_combine || x_is_row_major,
        "overlapped with combine, dispatched_buffer must be ROW_MAJOR (got {} {})",
        dispatched_buffer.dtype(),
        dispatched_buffer.layout());
    // Combine's forwarding depth is the model's to choose; there is no depth that is right for every model.
    TT_FATAL(
        combine_fwd_vc_pages.has_value() == overlap_combine,
        "combine_fwd_vc_pages is combine's and must be passed exactly when overlapping with combine "
        "(dispatched_metadata {}, combine_fwd_vc_pages {})",
        overlap_combine ? "passed" : "omitted",
        combine_fwd_vc_pages.has_value() ? "passed" : "omitted");
    if (x_is_row_major) {
        output = ttnn::empty(
            dispatched_buffer.logical_shape(),
            tt::tt_metal::DataType::BFLOAT8_B,
            tt::tt_metal::Layout::TILE,
            dispatched_buffer.device(),
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    } else if (fused_half_runs) {
        output = ttnn::empty(
            dispatched_buffer.logical_shape(),
            dispatched_buffer.dtype(),
            dispatched_buffer.layout(),
            dispatched_buffer.device(),
            dispatched_buffer.memory_config());
    }

    // The L1 arena both halves' circular buffers are laid over, allocated here rather than
    // inside the op: the program keeps a raw pointer to this buffer and re-reads its address on
    // every program-cache hit, so it must be owned by something that outlives the program. One
    // shard per worker core, which gives every core an arena at one common L1 address.
    //
    // Overlapped with combine the arena spans every worker core, because combine lays its rings and control
    // region over it on rows 0-1, and it takes what L1 is free up to the same budget. Its address is a
    // compile-time argument of combine's kernels, so it is hashed below rather than re-read on a cache hit.
    std::optional<ttnn::Tensor> l1_arena;
    if (fused_half_runs && overlap_combine) {
        auto* device = dispatched_buffer.device();
        // (combine's own ring semaphores first: persistent L1, made once - not inside the build below, under an arena
        // holding every free byte)
        combine::prepare_ring_semaphores(device);
        const auto grid = device->compute_with_storage_grid_size();
        const tt::tt_metal::CoreRangeSet all_workers(
            tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord{0, 0}, tt::tt_metal::CoreCoord{grid.x - 1, grid.y - 1}));
        const auto free_l1 = device->allocator()->get_statistics(tt::tt_metal::BufferType::L1);
        const uint32_t arena_bytes =
            std::min<uint32_t>(hybrid_l1_arena_bytes(device), static_cast<uint32_t>(free_l1.largest_free_block_bytes)) &
            ~static_cast<uint32_t>(63);
        const uint32_t cols = arena_bytes / 2;
        const uint32_t num_workers = static_cast<uint32_t>(grid.x * grid.y);
        if (device->allocator()->get_num_banks(tt::tt_metal::BufferType::L1) == num_workers) {
            // One L1 bank per worker core, so an interleaved buffer of one arena-sized row per bank lays the same
            // [address, address + arena_bytes) on every core -- what the height-sharded one below does, at a tenth
            // of the host cost: building the sharded buffer's page mapping took ~0.2 ms a call.
            l1_arena = ttnn::empty(
                ttnn::Shape({num_workers, cols}),
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::Layout::ROW_MAJOR,
                device,
                tt::tt_metal::MemoryConfig{
                    tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1});
        } else {
            l1_arena = ttnn::empty(
                ttnn::Shape({num_workers, cols}),
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::Layout::ROW_MAJOR,
                device,
                tt::tt_metal::MemoryConfig{
                    tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
                    tt::tt_metal::BufferType::L1,
                    tt::tt_metal::ShardSpec{all_workers, {1, cols}, tt::tt_metal::ShardOrientation::ROW_MAJOR}});
        }
        TT_FATAL(
            l1_arena->buffer()->aligned_size_per_bank() >= arena_bytes,
            "hybrid routed expert overlapped with combine: the L1 arena holds {} B a core, {} B were asked for",
            l1_arena->buffer()->aligned_size_per_bank(),
            arena_bytes);
    } else if (fused_half_runs) {
        auto* device = dispatched_buffer.device();
        const uint32_t arena_bytes = hybrid_l1_arena_bytes(device);
        // Whole bfloat16 elements. hybrid_l1_arena_bytes rounds down to 64B units, so the halving
        // is exact; check it here rather than trust a rule that lives in another file, because an
        // odd byte count would silently drop the tail of every core's shard instead of failing.
        TT_FATAL(
            arena_bytes % 2 == 0, "arena is {} bytes, which is not a whole number of bfloat16 elements", arena_bytes);
        const uint32_t cols = arena_bytes / 2;
        const tt::tt_metal::CoreRangeSet grid(tt::tt_metal::CoreRange(
            tt::tt_metal::CoreCoord{0, kOriginY}, tt::tt_metal::CoreCoord{kGridX - 1, kOriginY + kGridY - 1}));
        l1_arena = ttnn::empty(
            ttnn::Shape({kGridX * kGridY, cols}),
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::Layout::ROW_MAJOR,
            device,
            tt::tt_metal::MemoryConfig{
                tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
                tt::tt_metal::BufferType::L1,
                tt::tt_metal::ShardSpec{grid, {1, cols}, tt::tt_metal::ShardOrientation::ROW_MAJOR}});
    }

    using OperationType = HybridRoutedExpertFfnDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .m_tiles = m_tiles,
            .experts_per_chip = experts_per_chip,
            .x_is_row_major = x_is_row_major,
            .activation = activation,
            .fuse_bias = has_bias,
            .compute_kernel_config = compute_kernel_config.has_value()
                                         ? std::optional<ttnn::DeviceComputeKernelConfig>(*compute_kernel_config)
                                         : std::nullopt,
            .hybrid_token_threshold = hybrid_token_threshold,
            .overlap_combine = overlap_combine,
            .combine_axis = combine_axis,
            .combine_num_links = combine_num_links,
            .num_experts_per_tok = num_experts_per_tok,
            .seq_len_per_chip = seq_len_per_chip,
            .combine_fwd_vc_pages = combine_fwd_vc_pages,
            .fwd_arrived = fwd_arrived_semaphore,
            .final_arrived = final_arrived_semaphore,
            .expert_go = expert_go_semaphore,
            .channel_semaphores = channel_semaphores,
            .fwd_arrived_addr = semaphore_addr(fwd_arrived_semaphore),
            .final_arrived_addr = semaphore_addr(final_arrived_semaphore),
            .expert_go_addr = semaphore_addr(expert_go_semaphore),
            .channel_semaphore_addrs = semaphore_addrs(channel_semaphores),
            .l1_arena_addr = overlap_combine && l1_arena.has_value()
                                 ? static_cast<uint32_t>(l1_arena->mesh_buffer().address())
                                 : 0u},
        OperationType::tensor_args_t{
            .x = dispatched_buffer,
            .gate_projs = gate_projs,
            .up_projs = up_projs,
            .down_projs = down_projs,
            .counts = expert_token_counts,
            .global_expert_idx_table = global_expert_idx_table,
            .output = output,
            .expert_region_offsets = expert_region_offsets,
            .gate_biases = has_bias ? *gate_biases : std::vector<ttnn::Tensor>{},
            .up_biases = has_bias ? *up_biases : std::vector<ttnn::Tensor>{},
            .down_biases = has_bias ? *down_biases : std::vector<ttnn::Tensor>{},
            .l1_arena = l1_arena,
            .dispatched_metadata = dispatched_metadata,
            .expert_offsets = expert_offsets,
            .replicated_global_expert_idx_table = replicated_global_expert_idx_table,
            .forwarding_buffer = forwarding_buffer,
            .weight_table = weight_address_table});
}

uint32_t hybrid_routed_expert_moe_channel_semaphore_count(ttnn::MeshDevice* mesh_device, uint32_t combine_axis) {
    return combine::channel_semaphore_count(
        static_cast<uint32_t>(mesh_device->shape()[static_cast<int32_t>(combine_axis)]));
}

ttnn::Tensor hybrid_routed_expert_moe_forwarding_buffer(
    ttnn::MeshDevice* mesh_device,
    uint32_t emb_dim,
    uint32_t experts_per_chip,
    uint32_t num_experts_per_tok,
    uint32_t seq_len_per_chip,
    uint32_t combine_fwd_vc_pages,
    uint32_t combine_axis,
    uint32_t combine_num_links) {
    // The same fields combine_attributes hands combine, so the spec matches what validate_overlap expects.
    const combine::CombineFabric2dParams params{
        .device = mesh_device,
        .experts_per_chip = experts_per_chip,
        .num_experts_per_tok = num_experts_per_tok,
        .seq_len_per_chip = seq_len_per_chip,
        .axis = combine_axis,
        .num_links = combine_num_links,
        .fwd_vc_pages = combine_fwd_vc_pages,
    };
    return create_device_tensor(
        combine::forwarding_buffer_spec(params, emb_dim * static_cast<uint32_t>(sizeof(uint16_t))), mesh_device);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::hybrid_routed_expert_ffn
