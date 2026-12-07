// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_attention_cyclic.hpp"

#include <algorithm>
#include <array>
#include <mutex>
#include <set>
#include <string>
#include <tt-logger/tt-logger.hpp>
#include <tuple>

#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/cyclic_sdpa_bw/device/cyclic_sdpa_bw_program_factory.hpp"
#include "metal/ops/ring_cyclic_sdpa_bw/ring_cyclic_sdpa_bw.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace ttml::ops::distributed {

namespace {

using ttml::metal::AttentionMaskType;
using ttml::metal::ops::RingLoadBalancing;

constexpr auto kFp32 = ttnn::DataType::FLOAT32;

// Measured per-core throughput of the cyclic backward at d = 64, kernel alone (cyclic_sdpa_bw README, "The
// knobs"), TFLOP/s, indexed by Bt. Only the ratios matter here.
float per_core_rate(uint32_t rows_per_block_tiles) {
    switch (rows_per_block_tiles) {
        case 1U: return 0.13F;
        case 2U: return 0.33F;
        case 4U: return 0.55F;
        default: return 0.0F;
    }
}

uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap) {
    uint32_t g = std::min(n, cap);
    while (g > 1U && n % g != 0U) {
        --g;
    }
    return std::max(g, 1U);
}

}  // namespace

CyclicBlockPlan plan_cyclic_backward_blocks(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const core::distributed::CpSharding sharding,
    const uint32_t requested,
    const uint32_t kv_partials) {
    const auto [batch, heads, local_rows, dim] = query.logical_shape().to_array_4D();
    const uint32_t kv_heads = key.logical_shape()[1];
    const bool zigzag = sharding == core::distributed::CpSharding::ZigZag;
    const uint32_t chunk = zigzag ? local_rows / 2U : local_rows;
    // A zig-zag dense step runs two chunk pairs per head that share the visiting chunk's dK / dV.
    const uint32_t pairs = zigzag ? 2U : 1U;
    const uint32_t slices = batch * heads * pairs;
    TT_FATAL(
        kv_partials >= 1U && (heads / kv_heads) % kv_partials == 0U,
        "cyclic ring backward: kv_partials {} must divide the {} query heads per key head",
        kv_partials,
        heads / kv_heads);
    // The unit that must stay on one group is the dK / dV partial.
    const uint32_t kv_slices = batch * kv_heads * kv_partials;
    const bool slices_share_outputs = zigzag || heads != kv_heads * kv_partials;
    const auto grid = query.device()->compute_with_storage_grid_size();

    CyclicBlockPlan best{};
    float best_score = 0.0F;
    std::string reason;
    const std::array<uint32_t, 3> heights = {4U, 2U, 1U};
    for (const uint32_t Bt : heights) {
        if (requested != 0U && Bt != requested) {
            continue;
        }
        const uint32_t block_rows = 2U * Bt * tt::constants::TILE_HEIGHT;
        if (chunk % block_rows != 0U) {
            reason += fmt::format("Bt={}: {} rows not a multiple of {}; ", Bt, chunk, block_rows);
            continue;
        }
        const uint32_t C = chunk / block_rows;
        try {
            const auto layout = ttml::metal::ops::cyclic_sdpa_bw::device::plan_layout(grid, chunk, Bt, slices);
            const uint32_t groups =
                slices_share_outputs ? largest_divisor_at_most(kv_slices, layout.groups) : layout.groups;
            const CyclicBlockPlan plan{
                .rows_per_block_tiles = Bt,
                .cores_per_group = C,
                .groups = groups,
                .cores = groups * C,
                .kv_partials = kv_partials};
            const float score = static_cast<float>(plan.cores) * per_core_rate(Bt);
            if (score > best_score) {
                best = plan;
                best_score = score;
            }
        } catch (const std::exception&) {
            reason += fmt::format("Bt={}: C={} has no rectangle on the grid; ", Bt, C);
        }
    }
    TT_FATAL(
        best.rows_per_block_tiles != 0U,
        "cyclic ring backward: no block height fits a chunk of {} rows on the {}x{} grid ({})",
        chunk,
        grid.x,
        grid.y,
        reason);

    static std::mutex mutex;
    static std::set<std::string> logged;
    const std::string key_str = fmt::format(
        "{}x{}/{}x{}x{}/{}/{}/{}", batch, heads, kv_heads, local_rows, dim, zigzag ? 1 : 0, requested, kv_partials);
    std::scoped_lock lock(mutex);
    if (logged.insert(key_str).second) {
        log_info(
            tt::LogAlways,
            "cyclic ring backward: {} query / {} key heads x {} dK/dV partials x batch {}, {} rows per chip ({}, chunk "
            "{}): block height {} tiles, {} groups of {} cores = {} of {} cores{}",
            heads,
            kv_heads,
            kv_partials,
            batch,
            local_rows,
            zigzag ? "zig-zag" : "contiguous",
            chunk,
            best.rows_per_block_tiles,
            best.groups,
            best.cores_per_group,
            best.cores,
            grid.x * grid.y,
            reason.empty() ? "" : " (" + reason + ")");
    }
    return best;
}

CyclicRingGrads cyclic_ring_backward(const CyclicRingBackwardArgs& args) {
    using ttnn_fixed::distributed::RingShiftDirection;
    const bool zigzag = args.sharding == core::distributed::CpSharding::ZigZag;
    TT_FATAL(
        !zigzag || args.mask_type == AttentionMaskType::Causal,
        "Zig-zag CP sharding balances causal attention only");
    const uint32_t kv_partials = std::max(1U, args.kv_partials);
    const uint32_t Bt =
        plan_cyclic_backward_blocks(args.query, args.key, args.sharding, args.rows_per_block_tiles, kv_partials)
            .rows_per_block_tiles;
    const auto load_balancing = zigzag ? RingLoadBalancing::ZigZag : RingLoadBalancing::None;

    // D = rowsum(dO * O): the multiply's FP32 output is exact for bf16 inputs. The cyclic kernels read the
    // statistics from column 0 of each row's tile, so (B, H, S, 1) serves as it is.
    const ttnn::Tensor row_scalar = ttml::ttnn_fixed::sum_ttnn(
        ttnn::multiply(args.grad_output, args.attn_output, kFp32), /*dim=*/3, /*keep_dim=*/true);

    // dK / dV: one accumulator per partial, plane-major (head j * G + g is subgroup j of key head g).
    const auto [kv_batch, kv_heads, kv_rows, kv_dim] = args.key.logical_shape().to_array_4D();
    const auto partial_zeros = [&](const ttnn::Tensor& like) {
        if (kv_partials == 1U) {
            return ttnn::zeros_like(like, kFp32);
        }
        return ttnn::zeros(
            ttnn::Shape{kv_batch, kv_heads * kv_partials, kv_rows, kv_dim},
            kFp32,
            like.layout(),
            std::ref(*like.device()),
            like.memory_config());
    };
    CyclicRingGrads accum{
        .query = ttnn::zeros_like(args.query, kFp32),
        .key = partial_zeros(args.key),
        .value = partial_zeros(args.value)};

    // dQ stays in the kernels' tile-transposed form from the first launch to the last (a zero accumulator is in
    // both forms); only the last launch, which covers every row of every chip, writes it back in the natural layout.
    const auto launch = [&](const ttnn::Tensor& k,
                            const ttnn::Tensor& v,
                            uint32_t step,
                            AttentionMaskType launch_mask,
                            bool last) {
        auto [gq, gk, gv] = ttml::metal::ring_cyclic_sdpa_bw(
            args.query,
            k,
            v,
            args.grad_output,
            args.lse,
            row_scalar,
            args.ring_size,
            args.cp_axis,
            step,
            launch_mask,
            ttml::metal::RingCyclicDirection::Backward,
            Bt,
            /*use_barrier=*/false,
            /*accumulate_into_outputs=*/true,
            accum.query,
            accum.key,
            accum.value,
            load_balancing,
            /*grad_query_in_tile_transposed=*/true,
            /*grad_query_out_tile_transposed=*/!last,
            kv_partials);
        accum.query = gq;
        accum.key = gk;
        accum.value = gv;
    };

    const bool reuse = !args.k_steps.empty();
    ttnn::Tensor k_current = args.k_last;
    ttnn::Tensor v_current = args.v_last;
    for (uint32_t step = args.ring_size - 1U; step >= 1U; --step) {
        const ttnn::Tensor& k = reuse ? args.k_steps[step] : k_current;
        const ttnn::Tensor& v = reuse ? args.v_steps[step] : v_current;
        // Contiguous: the op skips the chips whose visiting chunk is later and runs the rest dense. Zig-zag: (1, 0)
        // and the pair get_ring_step_work picks, both full blocks, as one launch on every chip.
        launch(k, v, step, zigzag ? AttentionMaskType::None : args.mask_type, /*last=*/false);
        if (!reuse && step > 1U) {
            k_current = ttnn_fixed::distributed::ring_shift(k_current, args.cp_axis, RingShiftDirection::Forward);
            v_current = ttnn_fixed::distributed::ring_shift(v_current, args.cp_axis, RingShiftDirection::Forward);
        }
        // dK / dV follow the K / V they belong to; after step 1's shift they are back on their own chip.
        accum.key = ttnn_fixed::distributed::ring_shift(accum.key, args.cp_axis, RingShiftDirection::Forward);
        accum.value = ttnn_fixed::distributed::ring_shift(accum.value, args.cp_axis, RingShiftDirection::Forward);
    }

    // Step 0, on the chip's own K/V.
    if (zigzag) {
        launch(args.key, args.value, 0U, AttentionMaskType::None, /*last=*/false);    // (1, 0)
        launch(args.key, args.value, 0U, AttentionMaskType::Causal, /*last=*/true);  // (0, 0), (1, 1)
    } else {
        launch(args.key, args.value, 0U, args.mask_type, /*last=*/true);
    }

    // The partials have travelled the ring with K / V and are home now: one sum over the planes.
    if (kv_partials > 1U) {
        const auto sum_planes = [&](const ttnn::Tensor& partials) {
            const ttsl::SmallVector<uint32_t> step = {1U, 1U, 1U, 1U};
            ttnn::Tensor sum;
            for (uint32_t j = 0; j < kv_partials; ++j) {
                const ttsl::SmallVector<uint32_t> start = {0U, j * kv_heads, 0U, 0U};
                const ttsl::SmallVector<uint32_t> stop = {kv_batch, (j + 1U) * kv_heads, kv_rows, kv_dim};
                const ttnn::Tensor plane = ttnn::slice(partials, start, stop, step);
                sum = j == 0U ? plane : ttnn::add(sum, plane);
            }
            return sum;
        };
        accum.key = sum_planes(accum.key);
        accum.value = sum_planes(accum.value);
    }
    return accum;
}

}  // namespace ttml::ops::distributed
