// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused SDPA under a block-sparse mask, with the kernels skipping the key tiles outside each query tile's ranges
// (ops::SpanMask) against visiting every key tile under the same mask. Times the forward, the dQ op, the dK/dV op and
// the sum of the dK/dV op's partial slots.
//
// The keys are a context followed by the query rows themselves. Each block of 8 query rows sees the context keys in a
// window before its anchor, and its own 8 rows; the anchors are spread evenly over the context.
//
// Usage: sdpa_span_mask_benchmark [scenario-name-substring]
// Env:   TTML_SDPA_SPAN_BENCH_WARMUP (default 2), TTML_SDPA_SPAN_BENCH_MEASURE (default 10),
//        TTML_SDPA_SPAN_BENCH_ROUNDS (default 3; the two variants alternate and the median is printed)

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "autograd/auto_context.hpp"
#include "benchmark_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/sdpa_kv_units.hpp"
#include "metal/operations.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_kv_device_operation.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_q_device_operation.hpp"
#include "ops/span_mask.hpp"
#include "test_utils/random_data.hpp"

namespace {

constexpr uint32_t kBlock = 8U;

struct Scenario {
    std::string name;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t dim;
    uint32_t num_queries;
    uint32_t context;
    uint32_t window;
};

const std::vector<Scenario> kScenarios = {
    {"h8kv1d128_q4096_c1024_w2048", 8U, 1U, 128U, 4096U, 1024U, 2048U},
    {"h8kv1d128_q4096_c4096_w2048", 8U, 1U, 128U, 4096U, 4096U, 2048U},
};

std::vector<uint32_t> key_spans(const Scenario& sc) {
    const uint32_t blocks = sc.num_queries / kBlock;
    std::vector<uint32_t> spans;
    spans.reserve(4U * sc.num_queries);
    for (uint32_t row = 0; row < sc.num_queries; ++row) {
        const uint32_t block = row / kBlock;
        const uint32_t anchor = 1U + block * (sc.context - 2U) / (blocks - 1U);
        const uint32_t seen = anchor + row % kBlock + 1U;
        const uint32_t start = std::min(anchor, seen > sc.window ? seen - sc.window : 0U);
        const uint32_t own = sc.context + block * kBlock;
        spans.insert(spans.end(), {start, anchor, own, own + kBlock});
    }
    return spans;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace ttml;
    const std::string filter = argc > 1 ? argv[1] : "";
    const uint32_t num_warmup = benchmark_utils::env_or("TTML_SDPA_SPAN_BENCH_WARMUP", 2U);
    const uint32_t num_measure = benchmark_utils::env_or("TTML_SDPA_SPAN_BENCH_MEASURE", 10U);
    const uint32_t num_rounds = benchmark_utils::env_or("TTML_SDPA_SPAN_BENCH_ROUNDS", 3U);

    autograd::ctx().open_device();
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    const auto grid = device->compute_with_storage_grid_size();
    const auto num_cores = static_cast<uint32_t>(grid.x * grid.y);
    constexpr auto mask_type = metal::AttentionMaskType::Arbitrary;

    fmt::print("grid {}x{}, warmup {}, measured {}, rounds {}\n", grid.x, grid.y, num_warmup, num_measure, num_rounds);
    fmt::print(
        "{:<30} {:<10} {:>12} {:>12} {:>8} {:>10}\n",
        "scenario",
        "part",
        "all keys us",
        "ranges us",
        "speedup",
        "AICLK");
    for (const Scenario& sc : kScenarios) {
        if (!filter.empty() && sc.name.find(filter) == std::string::npos) {
            continue;
        }
        const uint32_t num_keys = sc.context + sc.num_queries;
        const uint32_t seed = benchmark_utils::seed_from_name(sc.name);
        const auto uniform = [&](uint32_t heads, uint32_t rows, uint32_t s) {
            return core::from_xtensor(
                test_utils::make_uniform_xarray<float>(
                    std::array<std::size_t, 4>{1U, heads, rows, sc.dim}, -1.0F, 1.0F, s),
                device);
        };
        const auto query = uniform(sc.q_heads, sc.num_queries, seed);
        const auto key = uniform(sc.kv_heads, num_keys, seed + 1U);
        const auto value = uniform(sc.kv_heads, num_keys, seed + 2U);
        const auto grad_output = uniform(sc.q_heads, sc.num_queries, seed + 3U);
        const ops::SpanMask spans(key_spans(sc), sc.num_queries, num_keys, device);
        const auto& mask = spans.mask();

        // [all keys, ranges]
        const std::array<metal::DeviceTileRanges, 2> key_ranges = {metal::DeviceTileRanges{}, spans.key_tile_ranges()};
        const uint32_t St = sc.num_queries / 32U;
        const uint32_t Kt = num_keys / 32U;
        uint64_t visited = 0U;
        for (std::size_t i = 0; i < key_ranges[1][0].size(); i += 2U) {
            visited += key_ranges[1][0][i + 1U] - key_ranges[1][0][i];
        }
        const metal::DeviceTileRanges query_ranges = {metal::transpose_tile_ranges(key_ranges[1][0], St, Kt)};
        const uint32_t slots = metal::pick_kv_partial_slots(
            query_ranges,
            {.num_rows = sc.kv_heads * Kt,
             .Kt = Kt,
             .St = St,
             .heads_per_group = sc.q_heads / sc.kv_heads,
             .num_cores = num_cores});
        fmt::print(
            "{}: {} of {} key tiles visited ({:.1f}%), {} partial slots\n",
            sc.name,
            visited,
            static_cast<uint64_t>(St) * Kt,
            100.0 * static_cast<double>(visited) / (static_cast<double>(St) * Kt),
            slots);

        const auto forward = [&](std::size_t v) {
            return metal::sdpa_fw(
                query,
                key,
                value,
                mask_type,
                mask,
                0.0F,
                /*return_intermediates=*/true,
                /*gate=*/std::nullopt,
                /*program_config=*/{},
                key_ranges[v]);
        };
        const auto fw = forward(1U);
        const auto& attn_output = fw[0].value();
        const auto& intermediates = fw[1].value();
        const auto grad_q = [&](std::size_t v) {
            return ttnn::prim::ttml_sdpa_q_bw(
                grad_output,
                attn_output,
                query,
                key,
                value,
                mask_type,
                mask,
                intermediates,
                0.0F,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                0U,
                key_ranges[v]);
        };
        const auto u_scaler = std::get<1>(grad_q(1U));
        const auto grad_kv = [&](std::size_t v) {
            return ttnn::prim::ttml_sdpa_kv_bw(
                grad_output,
                query,
                key,
                value,
                mask_type,
                mask,
                intermediates,
                u_scaler,
                0.0F,
                {},
                std::nullopt,
                std::nullopt,
                0U,
                v == 0U ? metal::DeviceTileRanges{} : query_ranges,
                v == 0U ? 1U : slots);
        };
        const auto backward = [&](std::size_t v) {
            return metal::sdpa_bw(
                grad_output,
                attn_output,
                query,
                key,
                value,
                intermediates,
                mask_type,
                mask,
                0.0F,
                std::nullopt,
                std::nullopt,
                {},
                {},
                key_ranges[v]);
        };

        const std::array<std::pair<const char*, std::function<void(std::size_t)>>, 4> parts = {{
            {"sdpa_fw", [&](std::size_t v) { (void)forward(v); }},
            {"dQ", [&](std::size_t v) { (void)grad_q(v); }},
            {"dK/dV", [&](std::size_t v) { (void)grad_kv(v); }},
            {"sdpa_bw", [&](std::size_t v) { (void)backward(v); }},
        }};
        std::array<std::array<double, 2>, 4> us{};
        for (std::size_t p = 0; p < parts.size(); ++p) {
            const auto& run = parts[p].second;
            std::array<std::vector<double>, 2> rounds;
            for (uint32_t r = 0; r < num_rounds; ++r) {
                for (std::size_t v = 0; v < 2U; ++v) {
                    rounds[v].push_back(
                        benchmark_utils::time_device_avg_us(*device, num_warmup, num_measure, [&] { run(v); }));
                }
            }
            // The clock while the op runs, outside the timed loops.
            for (uint32_t i = 0; i < num_measure; ++i) {
                run(0U);
            }
            const int aiclk = device->get_clock_rate_mhz();
            tt::tt_metal::distributed::Synchronize(*device, std::nullopt);
            us[p] = {benchmark_utils::median(rounds[0]), benchmark_utils::median(rounds[1])};
            fmt::print(
                "{:<30} {:<10} {:>12.1f} {:>12.1f} {:>7.2f}x {:>6} MHz\n",
                sc.name,
                parts[p].first,
                us[p][0],
                us[p][1],
                benchmark_utils::speedup_x(us[p][0], us[p][1]),
                aiclk);
        }
        // sdpa_bw is the dQ op, the dK/dV op and, with more than one slot, the sum of the slots.
        fmt::print(
            "{:<30} {:<10} {:>12.1f} {:>12.1f}   (sdpa_bw - dQ - dK/dV)\n",
            sc.name,
            "slot sum",
            us[3][0] - us[1][0] - us[2][0],
            us[3][1] - us[1][1] - us[2][1]);
    }
    autograd::ctx().close_device();
    return 0;
}
