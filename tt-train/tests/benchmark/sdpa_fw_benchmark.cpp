// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SDPA forward on the consumer shapes: the program factory's default chunking against this same kernel
// pinned to the chunking main used (one query tile-row, four K/V tiles per step), plus any config given
// on the command line. Prints host microseconds per launch (the timed loop sits between two device
// syncs) and the speedup. main's own kernel is not timed here: build this file on the merge-base with
// run() calling sdpa_fw(query, key, value, sc.mask_type, mask, 0.0F, true, gate) to compare. Measured
// that way on Blackhole p150b (merge-base 0fff850f3c6 vs this branch at 136139c8062, us per launch), this
// kernel at main's chunking is within 0.9% of main's kernel on every row but the mask-tensor one, where it
// is 6.6% faster; so the speedups below are the chunking (and, with a mask tensor, the head stacking), not
// a kernel change, except for that 6.6%:
//
//   scenario                    main's kernel   this kernel, main's chunking   default pick
//   tinyllama_s2048_causal             1656.4                         1661.6          873.3
//   tinyllama_s4096_causal             6263.0                         6216.7         2526.8
//   llama8b_s2048_causal               3149.2                         3159.1         1309.3
//   tinyllama_s2048_nomask             3038.2                         3012.9         1224.6
//   tinyllama_s2048_arbitrary          4103.9                         3831.5         1374.8
//   llama8b_s2048_arbitrary          not timed                         6651.8         2086.9
//   tinyllama_s2048_causal_gate        1704.1                         1714.9          941.6
//
// Per-chip rows on p150b with a 120-core compute grid, at 8ac72dbac77 (warmup 3, measured 20). Qwen3.8 TP4
// is 6/1 heads at D=256, Llama-70B TP8 8/1 heads at D=128:
//   scenario                    main's chunking   default pick   picked Q/K/H
//   qwen3_8_tp4_s1024_causal              402.3          400.5       32/128/1
//   qwen3_8_tp4_s8192_causal            17537.2         6120.3      128/128/1
//   llama70b_tp8_s2048_causal             876.1          647.9       64/128/1
//   llama70b_tp8_s8192_causal           11811.1         4463.9      128/128/1
// All four outputs equal the pinned-main-chunk output. These are single-chip attention timings,
// not distributed training. At 130 cores the Llama-70B 2k row stays at q32/k128/h1 too: its 128
// two-row causal pairs cannot fill the grid. PR #62646 replaces that balance rule.
//
// Both tables and the training run below were measured before main was merged into this branch
// (a20a84e0ebc).
//
// Long-context training on the same device, at 8ac72dbac77: NanoLlama3 char, B=1, S=8192, six blocks, Hq/Hkv=6/3,
// D=64, AdamW, seed 5489. nano_gpt's reported median for steps 4..23: 135.8 ms with sdpa_fw pinned
// to q32/k128/h1 at the autograd call, 119.3 ms with the default pick. All 23 logged losses match.
// Both runs use this kernel; this is not a comparison against a build of main. Reproduce with
// training_shakespeare_nanollama3_char.yaml: batch_size=1, max_steps=23, model_save_interval=0,
// and nanollama3_char.yaml: max_sequence_length=8192. No other model/optimizer settings changed.
//
// Usage: sdpa_fw_benchmark [scenario-name-substring] [q_chunk_size,k_chunk_size,heads_per_item ...]
// Env:   TTML_SDPA_BENCH_WARMUP (default 2), TTML_SDPA_BENCH_MEASURE (default 10)

#include <fmt/format.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>
#include <tt-metalium/execution/distributed.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "benchmark_utils.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/common/const_utils.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/operations.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_config.hpp"
#include "test_utils/random_data.hpp"
#include "xtensor/generators/xbuilder.hpp"

namespace {

struct Scenario {
    std::string name;
    uint32_t batch;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t seq_len;
    uint32_t head_dim;
    ttml::metal::AttentionMaskType mask_type;
    bool gate = false;
};

// TinyLlama 1.1B (32/4 heads, D=64), Llama-3-8B style (32/8, D=128), then the other modes of the shared
// kernel on the TinyLlama shape: no mask, an explicit (causal) mask tensor (also on the Llama-3-8B shape),
// and the output gate.
const std::vector<Scenario> kScenarios = {
    // Per-chip full-attention shapes: Qwen3.8 TP4 and Llama-70B TP8.
    {"qwen3_8_tp4_s1024_causal", 1U, 6U, 1U, 1024U, 256U, ttml::metal::AttentionMaskType::Causal},
    {"qwen3_8_tp4_s8192_causal", 1U, 6U, 1U, 8192U, 256U, ttml::metal::AttentionMaskType::Causal},
    {"llama70b_tp8_s2048_causal", 1U, 8U, 1U, 2048U, 128U, ttml::metal::AttentionMaskType::Causal},
    {"llama70b_tp8_s8192_causal", 1U, 8U, 1U, 8192U, 128U, ttml::metal::AttentionMaskType::Causal},
    {"tinyllama_s2048_causal", 1U, 32U, 4U, 2048U, 64U, ttml::metal::AttentionMaskType::Causal},
    {"tinyllama_s4096_causal", 1U, 32U, 4U, 4096U, 64U, ttml::metal::AttentionMaskType::Causal},
    {"llama8b_s2048_causal", 1U, 32U, 8U, 2048U, 128U, ttml::metal::AttentionMaskType::Causal},
    {"tinyllama_s2048_nomask", 1U, 32U, 4U, 2048U, 64U, ttml::metal::AttentionMaskType::None},
    {"tinyllama_s2048_arbitrary", 1U, 32U, 4U, 2048U, 64U, ttml::metal::AttentionMaskType::Arbitrary},
    {"llama8b_s2048_arbitrary", 1U, 32U, 8U, 2048U, 128U, ttml::metal::AttentionMaskType::Arbitrary},
    {"tinyllama_s2048_causal_gate", 1U, 32U, 4U, 2048U, 64U, ttml::metal::AttentionMaskType::Causal, true},
};

// The chunking main ran: one query tile-row per item, four K/V tiles per step, no head stacking.
const ttml::metal::SDPAForwardProgramConfig kMainConfig{
    .q_chunk_size = 32U, .k_chunk_size = 128U, .heads_per_item = 1U};

struct Row {
    std::string label;
    double device_us = 0.0;
    double speedup = 0.0;  // main_chunking_us / device_us, both this kernel
    float max_abs_diff = 0.0F;
    std::string skipped;
};

uint32_t env_or(const char* name, uint32_t fallback) {
    if (const char* value = std::getenv(name)) {
        const int parsed = std::atoi(value);
        if (parsed > 0) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return fallback;
}

void run_scenario(
    const Scenario& sc,
    const std::vector<ttml::metal::SDPAForwardProgramConfig>& extra_configs,
    uint32_t num_warmup,
    uint32_t num_measure) {
    using namespace ttml;
    auto& device = autograd::ctx().get_device();

    const std::array<std::size_t, 4> q_shape{sc.batch, sc.q_heads, sc.seq_len, sc.head_dim};
    const std::array<std::size_t, 4> kv_shape{sc.batch, sc.kv_heads, sc.seq_len, sc.head_dim};
    const uint32_t seed = benchmark_utils::seed_from_name(sc.name);
    auto query = core::from_xtensor(test_utils::make_uniform_xarray<float>(q_shape, -1.0F, 1.0F, seed), &device);
    auto key = core::from_xtensor(test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 1U), &device);
    auto value = core::from_xtensor(test_utils::make_uniform_xarray<float>(kv_shape, -1.0F, 1.0F, seed + 2U), &device);

    std::optional<ttnn::Tensor> mask;
    if (sc.mask_type == metal::AttentionMaskType::Arbitrary) {
        xt::xarray<float> causal = xt::tril(xt::ones<float>({sc.seq_len, sc.seq_len}));
        causal.reshape({1UL, 1UL, sc.seq_len, sc.seq_len});
        mask = core::from_xtensor(causal, &device);
    }
    std::optional<ttnn::Tensor> gate;
    if (sc.gate) {
        gate = core::from_xtensor(test_utils::make_uniform_xarray<float>(q_shape, -4.0F, 4.0F, seed + 3U), &device);
    }
    auto run = [&](const metal::SDPAForwardProgramConfig& cfg) {
        return metal::sdpa_fw(query, key, value, sc.mask_type, mask, 0.0F, /*return_intermediates=*/true, gate, cfg)[0]
            .value();
    };
    auto time_cfg = [&](const metal::SDPAForwardProgramConfig& cfg) {
        return benchmark_utils::time_device_avg_us(device, num_warmup, num_measure, [&]() { (void)run(cfg); });
    };

    const double main_chunking_us = time_cfg(kMainConfig);  // this kernel at main's chunking, not main's kernel
    const xt::xarray<float> main_out = core::to_xtensor(run(kMainConfig));

    auto measure = [&](const std::string& label, const metal::SDPAForwardProgramConfig& cfg) {
        Row row{.label = label};
        row.device_us = time_cfg(cfg);
        row.speedup = benchmark_utils::speedup_x(main_chunking_us, row.device_us);
        const xt::xarray<float> out = core::to_xtensor(run(cfg));
        row.max_abs_diff = static_cast<float>(xt::amax(xt::abs(out - main_out))());
        return row;
    };

    // The default pick is what the model runs, so its failure fails the benchmark; the command-line
    // configs are optional and a config the shape cannot take is reported as skipped.
    std::vector<Row> rows;
    rows.push_back(measure("default (picked)", {}));
    for (const auto& cfg : extra_configs) {
        const std::string label = fmt::format("q{} k{} h{}", cfg.q_chunk_size, cfg.k_chunk_size, cfg.heads_per_item);
        try {
            rows.push_back(measure(label, cfg));
        } catch (const std::exception& e) {
            std::string_view what = e.what();  // first line only: TT_FATAL messages carry a backtrace
            rows.push_back(Row{.label = label, .skipped = std::string(what.substr(0, what.find('\n')))});
        }
    }

    fmt::print(
        "\n== {}: B={} Hq={} Hkv={} S={} D={} mask={} ==\n",
        sc.name,
        sc.batch,
        sc.q_heads,
        sc.kv_heads,
        sc.seq_len,
        sc.head_dim,
        sc.mask_type == metal::AttentionMaskType::Causal      ? (sc.gate ? "causal+gate" : "causal")
        : sc.mask_type == metal::AttentionMaskType::Arbitrary ? "arbitrary"
                                                              : "none");
    const auto grid = device.compute_with_storage_grid_size();
    const auto picked = metal::ops::sdpa_fw::device::resolve_chunks(
        {},
        metal::ops::sdpa_fw::device::shape_of(query, key, value, sc.mask_type, sc.gate, true),
        metal::available_l1_bytes(device),
        grid.x * grid.y);
    fmt::print(
        "default chunks: q={} k={} h={} on {} cores\n",
        picked.Sq_chunk_t * tt::constants::TILE_HEIGHT,
        picked.Sk_chunk_t * tt::constants::TILE_HEIGHT,
        picked.heads_per_item,
        grid.x * grid.y);
    fmt::print("this kernel at main's chunking (q=32, k=128, h=1): {:.1f} us\n", main_chunking_us);
    fmt::print("{:<20} {:>12} {:>9} {:>12}\n", "config", "device_us", "speedup", "max_abs_diff");
    for (const Row& row : rows) {
        if (row.skipped.empty()) {
            fmt::print(
                "{:<20} {:>12.1f} {:>8.3f}x {:>12.3e}\n", row.label, row.device_us, row.speedup, row.max_abs_diff);
        } else {
            fmt::print("{:<20} {:>12} {:>9} {:>12}  skipped: {}\n", row.label, "-", "-", "-", row.skipped);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string filter;
    std::vector<ttml::metal::SDPAForwardProgramConfig> extra_configs;
    for (int i = 1; i < argc; ++i) {
        ttml::metal::SDPAForwardProgramConfig cfg{};
        if (std::sscanf(argv[i], "%u,%u,%u", &cfg.q_chunk_size, &cfg.k_chunk_size, &cfg.heads_per_item) == 3) {
            extra_configs.push_back(cfg);
        } else {
            filter = argv[i];
        }
    }
    const uint32_t num_warmup = env_or("TTML_SDPA_BENCH_WARMUP", 2U);
    const uint32_t num_measure = env_or("TTML_SDPA_BENCH_MEASURE", 10U);
    try {
        ttml::autograd::ctx().open_device(tt::tt_metal::distributed::MeshShape(1, 1));
        ttml::autograd::ctx().get_device().enable_program_cache();
        fmt::print(
            "SDPA forward benchmark (warmup={} measure={}, host us per launch between two device syncs)\n",
            num_warmup,
            num_measure);
        for (const auto& sc : kScenarios) {
            if (!filter.empty() && sc.name.find(filter) == std::string::npos) {
                continue;
            }
            run_scenario(sc, extra_configs, num_warmup, num_measure);
        }
        ttml::autograd::ctx().close_device();
        return 0;
    } catch (const std::exception& e) {
        fmt::print(stderr, "sdpa_fw_benchmark failed: {}\n", e.what());
        return 1;
    }
}
