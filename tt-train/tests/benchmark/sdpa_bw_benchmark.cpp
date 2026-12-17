// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SDPA backward (dQ, then dK/dV) on causal per-chip GQA shapes: the program factory's pick of query heads per dQ
// item and K/V rows per dK/dV item (SDPABackwardProgramConfig, 0 = pick) against one head and one row per item,
// main's layout, plus any config given on the command line. Prints host microseconds per sdpa_bw call (the timed
// loop sits between two device syncs) and the speedup over one head and one row. main's own kernels are not timed
// here: build this file on the merge-base with run() calling sdpa_bw without the program config to compare.
//
// Measured on Blackhole p300c (QuietBox 2, one chip, 110-core grid), warmup 2, measured 10 (5 for the sweeps),
// us per call. "main" is main's own build of the sdpa_bw files; "1,1" is this kernel at main's layout; "pick" is
// the default:
//
//   scenario                          main       1,1      pick   picked   vs main
//   qwen3_8_tp4_h6kv1d256_s2k       3225.8    3113.9    2678.3      2,1     1.20x
//   qwen3_8_tp4_h6kv1d256_s4k      10893.5   10792.2    8516.4      6,1     1.28x
//   qwen3_8_tp4_h6kv1d256_s8k      42701.6   41535.5   22804.7      3,2     1.87x
//   qwen3_8_tp4_h6kv1d256_s16k    158309.1  155673.8   74914.7      6,4     2.11x
//   llama3_8b_tp4_h8kv2d128_s8k    30857.0   29922.6   17798.4      4,4     1.73x
//   llama70b_tp8_h8kv1d128_s8k     33757.9   32149.0   17971.7      4,2     1.88x
//
// The best forced config was within 3% of the pick everywhere except qwen 2k (3,1: 2552) and 4k (6,2: 7657), where
// the dK/dV model keeps one row. Training: TinyLlama 1.1B (32 / 4 heads, D=64, 22 blocks, recompute) on
// shakespeare char at batch 1, S = 8192, AdamW, seed 5489, steps 3-12 of a 12-step train.py run: main 2.87 s a step,
// this kernel 2.40 / 2.42 s (two runs around main's), so 16% off the step with identical losses.
//
// Usage: sdpa_bw_benchmark [scenario-name-substring] [dq] [heads_per_item,kv_rows_per_item ...]
//        dq: time the dQ kernel alone (grad_Q only); subtract from the full backward to get dK/dV.
// Env:   TTML_SDPA_BW_BENCH_WARMUP (default 2), TTML_SDPA_BW_BENCH_MEASURE (default 10)

#include <fmt/format.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "autograd/auto_context.hpp"
#include "benchmark_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "test_utils/random_data.hpp"

namespace {

struct Scenario {
    std::string name;
    uint32_t batch;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t seq_len;
    uint32_t head_dim;
};

// Qwen3.8-27B TP4 per chip (6 query heads, 1 K/V head, D=256), the consumer of tt-metal#69454, then Llama-3-8B
// TP4 per chip (8 / 2, D=128) and Llama-70B TP8 per chip (8 / 1, D=128).
const std::vector<Scenario> kScenarios = {
    {"qwen3_8_tp4_h6kv1d256_s2k", 1U, 6U, 1U, 2048U, 256U},
    {"qwen3_8_tp4_h6kv1d256_s4k", 1U, 6U, 1U, 4096U, 256U},
    {"qwen3_8_tp4_h6kv1d256_s8k", 1U, 6U, 1U, 8192U, 256U},
    {"qwen3_8_tp4_h6kv1d256_s16k", 1U, 6U, 1U, 16384U, 256U},
    {"llama3_8b_tp4_h8kv2d128_s8k", 1U, 8U, 2U, 8192U, 128U},
    {"llama70b_tp8_h8kv1d128_s8k", 1U, 8U, 1U, 8192U, 128U},
};

uint32_t env_or(const char* name, uint32_t fallback) {
    const char* value = std::getenv(name);
    return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : fallback;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace ttml;
    std::string filter;
    metal::SDPABackwardGrads grads{};
    std::vector<metal::SDPABackwardProgramConfig> configs = {
        {.heads_per_item = 0U, .kv_rows_per_item = 0U},  // the pick
        {.heads_per_item = 1U, .kv_rows_per_item = 1U},  // main's layout
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        unsigned heads = 0U;
        unsigned rows = 0U;
        if (arg == "dq") {
            grads = metal::SDPABackwardGrads{.key = false, .value = false};
        } else if (std::sscanf(argv[i], "%u,%u", &heads, &rows) == 2) {
            configs.push_back({.heads_per_item = heads, .kv_rows_per_item = rows});
        } else {
            filter = arg;
        }
    }
    const uint32_t num_warmup = env_or("TTML_SDPA_BW_BENCH_WARMUP", 2U);
    const uint32_t num_measure = env_or("TTML_SDPA_BW_BENCH_MEASURE", 10U);

    autograd::ctx().open_device();
    auto* device = &autograd::ctx().get_device();
    device->enable_program_cache();
    constexpr auto mask_type = metal::AttentionMaskType::Causal;

    fmt::print("{:<30} {:>8} {:>12} {:>9}\n", "scenario", "config", "us/call", "vs 1,1");
    for (const Scenario& sc : kScenarios) {
        if (!filter.empty() && sc.name.find(filter) == std::string::npos) {
            continue;
        }
        const uint32_t seed = benchmark_utils::seed_from_name(sc.name);
        const auto uniform = [&](uint32_t heads, uint32_t s) {
            return core::from_xtensor(
                test_utils::make_uniform_xarray<float>(
                    std::array<std::size_t, 4>{sc.batch, heads, sc.seq_len, sc.head_dim}, -1.0F, 1.0F, s),
                device);
        };
        const auto query = uniform(sc.q_heads, seed);
        const auto key = uniform(sc.kv_heads, seed + 1U);
        const auto value = uniform(sc.kv_heads, seed + 2U);
        const auto grad_output = uniform(sc.q_heads, seed + 3U);
        const auto fw = metal::sdpa_fw(query, key, value, mask_type, std::nullopt, 0.0F, /*return_intermediates=*/true);
        const auto& attn_output = fw[0].value();
        const auto& intermediates = fw[1].value();

        std::vector<double> times;
        for (const auto& config : configs) {
            const auto run = [&] {
                (void)metal::sdpa_bw(
                    grad_output,
                    attn_output,
                    query,
                    key,
                    value,
                    intermediates,
                    mask_type,
                    std::nullopt,
                    0.0F,
                    std::nullopt,
                    std::nullopt,
                    grads,
                    config);
            };
            const std::string label = config.heads_per_item == 0U && config.kv_rows_per_item == 0U
                                          ? std::string("pick")
                                          : fmt::format("{},{}", config.heads_per_item, config.kv_rows_per_item);
            double us = 0.0;
            try {
                us = benchmark_utils::time_device_avg_us(*device, num_warmup, num_measure, run);
            } catch (const std::exception& e) {
                // A forced config the shape cannot use (validation names why).
                fmt::print("{:<30} {:>8} {:>12}\n", sc.name, label, "rejected");
                continue;
            }
            times.push_back(us);
            // The pick (row 0) is timed before the one-head, one-row reference (row 1).
            const double reference = times.size() > 1U ? times[1] : 0.0;
            fmt::print("{:<30} {:>8} {:>12.1f}", sc.name, label, us);
            if (times.size() > 1U) {
                fmt::print(" {:>8.2f}x", benchmark_utils::speedup_x(reference, us));
            }
            fmt::print("\n");
            if (times.size() == 2U) {
                fmt::print(
                    "{:<30} {:>8} {:>12} {:>8.2f}x\n",
                    sc.name,
                    "pick",
                    "",
                    benchmark_utils::speedup_x(times[1], times[0]));
            }
        }
    }
    autograd::ctx().close_device();
    return 0;
}
