// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// clip_grad_norm benchmark: ttml::core::clip_grad_norm on the ttml::metal ops, against a composite of plain ttnn ops
//
// Gradient sets, one chip's share:
//   llama8b_tp4       Llama 3 8B under TP4: the replicated token embedding, the LM head shard, 65 norm weights and
//                     32 blocks of 4 matrices; 195 bf16 gradients, 2,353,536 tiles.
//   llama8b_tp4_fp32  the same in fp32 (training with reduce_dtype float32).
//   many_small        2,000 norm-sized gradients [1, 1, 1, 4096]: every tile padded, many segments per core, and
//                     the host cost per gradient.
// The gradients are built on the device, uniform in +-kValueRange; each parameter's value is its gradient tensor,
// as clip_grad_norm reads only the value's device and placement.
//
// Arms:
//   nothing_to_clip     clip_grad_norm with max_norm 1e30: grad_pow_sum, then clip_grads' early exit.
//   clipped             clip_grad_norm with max_norm halved on every call, from half the first norm, so that every
//                       call scales. A fixed max_norm would clip once: after that, bf16 rounding often leaves the
//                       coefficient at exactly 1, which the op skips.
//   error_if_nonfinite  clip_grad_norm(..., true) with nothing to clip: adds the norm-only launch and a host read.
//   grad_pow_sum        the Sum alone.
//   scale_pass          clipped minus nothing_to_clip: the second read and the write.
//   p1, p3              nothing_to_clip at the other kernel paths (llama8b_tp4 only).
//   composite           the baseline: the same clip from plain ttnn ops, see composite_clip_grad_norm().
// Each arm is device µs per call: time_device_avg_us over kNumMeasure calls between two syncs, the median of
// kNumRepeats rounds taken round-robin over the arms. Reported with GB/s over the gradient bytes moved (1x, 3x
// clipped, 2x for the scale pass, 5x for the composite: square reads and writes, sum reads, multiply_ reads and
// writes) and the % of 512 GB/s (a p150b's DRAM peak), the speedup against the composite, the host µs to enqueue one
// call, and the peak DRAM one call allocates.
// ============================================================================

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tt-metalium/execution/distributed.hpp>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "benchmark_utils.hpp"
#include "core/clip_grad_norm.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "serialization/serializable.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/binary/binary_composite.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/rand/rand.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"

namespace {

using ttml::benchmark_utils::capture_dram_peak;
using ttml::benchmark_utils::time_device_avg_us;

constexpr uint32_t kNumWarmup = 2U;
constexpr uint32_t kNumMeasure = 10U;
constexpr uint32_t kNumRepeats = 3U;
constexpr uint32_t kOnceWarmup = 1U;
constexpr uint32_t kOnceMeasure = 5U;
constexpr uint32_t kHostEnqueueCalls = 5U;
constexpr float kNothingToClip = 1e30F;
constexpr double kPeakGBps = 512.0;
// The clipped arm halves the norm on every call, (kNumWarmup + kNumMeasure) * kNumRepeats + 1 times in all. From a
// first norm of about 3e7 (llama8b_tp4) or 2e6 (many_small) it stays far above the 1e-6 in the coefficient.
constexpr float kValueRange = 1024.0F;

struct GradSet {
    std::string name;
    std::vector<ttnn::Shape> shapes;
    ttnn::DataType dtype;
};

std::vector<ttnn::Shape> llama8b_tp4_shapes() {
    std::vector<ttnn::Shape> shapes{
        ttnn::Shape({1U, 1U, 128256U, 4096U}),  // token embedding, replicated
        ttnn::Shape({1U, 1U, 32064U, 4096U}),   // LM head shard
    };
    for (uint32_t i = 0; i < 65U; ++i) {
        shapes.push_back(ttnn::Shape({1U, 1U, 1U, 4096U}));  // norm weights
    }
    for (uint32_t block = 0; block < 32U; ++block) {
        shapes.push_back(ttnn::Shape({1U, 1U, 1536U, 4096U}));  // fused q, k and v shards
        shapes.push_back(ttnn::Shape({1U, 1U, 4096U, 1024U}));  // attention output shard
        shapes.push_back(ttnn::Shape({1U, 1U, 7168U, 4096U}));  // fused gate and up projection shards
        shapes.push_back(ttnn::Shape({1U, 1U, 4096U, 3584U}));  // down projection shard
    }
    return shapes;
}

const std::vector<GradSet>& grad_sets() {
    static const std::vector<GradSet> sets = {
        {"llama8b_tp4", llama8b_tp4_shapes(), ttnn::DataType::BFLOAT16},
        {"llama8b_tp4_fp32", llama8b_tp4_shapes(), ttnn::DataType::FLOAT32},
        {"many_small", std::vector<ttnn::Shape>(2000U, ttnn::Shape({1U, 1U, 1U, 4096U})), ttnn::DataType::BFLOAT16},
    };
    return sets;
}

// The baseline: the same clip from plain ttnn ops, as a model without a fused clip would write it, in the gradients'
// dtype. Per gradient the sum of its squares (ttnn::square, then ttnn::sum to one value), the sums added, the norm
// by ttnn::sqrt, the coefficient min(max_norm / (norm + 1e-6), 1), and every gradient multiplied by it in place.
// p = 2, and no early exit: it always multiplies.
ttnn::Tensor composite_clip_grad_norm(const std::vector<ttnn::Tensor>& grads, float max_norm) {
    std::optional<ttnn::Tensor> total;
    for (const auto& grad : grads) {
        const auto sum = ttnn::sum(ttnn::square(grad), ttsl::SmallVector<int>{-2, -1}, /*keepdim=*/true);
        total = total.has_value() ? ttnn::add(*total, sum) : sum;
    }
    const auto norm = ttnn::sqrt(*total);
    const auto coef = ttnn::minimum(ttnn::div(max_norm, ttnn::add(norm, 1e-6F)), 1.0F);
    for (const auto& grad : grads) {
        ttnn::multiply_(grad, coef);
    }
    return norm;
}

struct Row {
    std::string set;
    std::string arm;
    double us = 0.0;
    double bytes = 0.0;  // gradient bytes the arm moves
    std::optional<double> baseline_us;
    std::optional<double> host_us;
    std::optional<size_t> dram_peak;
};

std::vector<Row> g_rows;

float norm_of(const ttml::autograd::TensorPtr& norm) {
    return ttml::core::to_vector(norm->get_value(ttml::autograd::PreferredPrecision::NATIVE)).front();
}

// Host µs to enqueue one call, each after a sync so the queue never pushes back.
template <typename Fn>
double host_enqueue_us(ttnn::distributed::MeshDevice& device, Fn&& fn) {
    double total_us = 0.0;
    for (uint32_t i = 0; i < kHostEnqueueCalls; ++i) {
        tt::tt_metal::distributed::Synchronize(device, std::nullopt);
        const auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        const auto t1 = std::chrono::high_resolution_clock::now();
        total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    tt::tt_metal::distributed::Synchronize(device, std::nullopt);
    return total_us / kHostEnqueueCalls;
}

void run_set(const GradSet& set, benchmark::State& state) {
    using ttml::benchmark_utils::median;
    auto& device = ttml::autograd::ctx().get_device();

    std::vector<ttnn::Tensor> grads;
    ttml::serialization::NamedParameters params;
    double grad_bytes = 0.0;
    const uint32_t seed = ttml::benchmark_utils::seed_from_name(set.name);
    for (size_t i = 0; i < set.shapes.size(); ++i) {
        grads.push_back(ttnn::rand(
            set.shapes[i],
            device,
            set.dtype,
            ttnn::Layout::TILE,
            ttnn::DRAM_MEMORY_CONFIG,
            -kValueRange,
            kValueRange,
            seed + static_cast<uint32_t>(i)));
        grad_bytes += static_cast<double>(grads.back().buffer()->size());
        auto param = ttml::autograd::create_tensor(grads.back());
        param->set_grad(grads.back());
        param->set_requires_grad(true);
        params[fmt::format("grad{:04}", i)] = param;
    }

    const auto nothing_to_clip = [&]() {
        return ttml::core::clip_grad_norm(params, kNothingToClip, 2.0F, /*error_if_nonfinite=*/false);
    };
    float max_norm = norm_of(nothing_to_clip());
    ttml::autograd::TensorPtr last_clipped_norm;
    const auto clipped = [&]() {
        max_norm *= 0.5F;
        last_clipped_norm = ttml::core::clip_grad_norm(params, max_norm, 2.0F, /*error_if_nonfinite=*/false);
    };
    const auto error_if_nonfinite = [&]() {
        (void)ttml::core::clip_grad_norm(params, kNothingToClip, 2.0F, /*error_if_nonfinite=*/true);
    };
    const auto grad_pow_sum = [&]() { (void)ttml::metal::grad_pow_sum(grads, 2.0F); };
    // With max_norm 1e30 the coefficient is 1, so the baseline leaves the gradients alone too.
    const auto composite = [&]() { (void)composite_clip_grad_norm(grads, kNothingToClip); };

    std::map<std::string, std::vector<double>> samples;
    ttml::autograd::TensorPtr last_unclipped_norm;
    for (uint32_t repeat = 0; repeat < kNumRepeats; ++repeat) {
        // Nothing to clip leaves the gradients alone, so every call of a round must return the same norm.
        const float first_unclipped = norm_of(nothing_to_clip());
        samples["nothing_to_clip"].push_back(
            time_device_avg_us(device, kNumWarmup, kNumMeasure, [&]() { last_unclipped_norm = nothing_to_clip(); }));
        if (std::bit_cast<uint32_t>(norm_of(last_unclipped_norm)) != std::bit_cast<uint32_t>(first_unclipped)) {
            throw std::runtime_error(fmt::format("{}: the norm changed although nothing was clipped", set.name));
        }
        samples["clipped"].push_back(time_device_avg_us(device, kNumWarmup, kNumMeasure, clipped));
        samples["error_if_nonfinite"].push_back(
            time_device_avg_us(device, kNumWarmup, kNumMeasure, error_if_nonfinite));
        samples["grad_pow_sum"].push_back(time_device_avg_us(device, kNumWarmup, kNumMeasure, grad_pow_sum));
        samples["composite"].push_back(time_device_avg_us(device, kNumWarmup, kNumMeasure, composite));
    }
    // The last call must still have clipped: its norm above its max_norm.
    if (!(norm_of(last_clipped_norm) > max_norm)) {
        throw std::runtime_error(fmt::format(
            "{}: the last clipped call did not clip (norm {}, max_norm {})",
            set.name,
            norm_of(last_clipped_norm),
            max_norm));
    }

    const double baseline_us = median(samples["composite"]);
    const double nothing_us = median(samples["nothing_to_clip"]);
    const double clipped_us = median(samples["clipped"]);
    g_rows.push_back(Row{
        .set = set.name,
        .arm = "nothing_to_clip",
        .us = nothing_us,
        .bytes = grad_bytes,
        .baseline_us = baseline_us,
        .host_us = host_enqueue_us(device, nothing_to_clip),
        .dram_peak = capture_dram_peak(set.name + "/nothing_to_clip", nothing_to_clip),
    });
    g_rows.push_back(Row{
        .set = set.name,
        .arm = "clipped",
        .us = clipped_us,
        .bytes = 3.0 * grad_bytes,
        .baseline_us = baseline_us,
        .dram_peak = capture_dram_peak(set.name + "/clipped", clipped),
    });
    g_rows.push_back(Row{
        .set = set.name,
        .arm = "error_if_nonfinite",
        .us = median(samples["error_if_nonfinite"]),
        .bytes = grad_bytes,
        .baseline_us = baseline_us,
    });
    g_rows.push_back(Row{
        .set = set.name,
        .arm = "grad_pow_sum",
        .us = median(samples["grad_pow_sum"]),
        .bytes = grad_bytes,
        .dram_peak = capture_dram_peak(set.name + "/grad_pow_sum", grad_pow_sum),
    });
    g_rows.push_back(
        Row{.set = set.name, .arm = "scale_pass", .us = clipped_us - nothing_us, .bytes = 2.0 * grad_bytes});
    if (set.name == "llama8b_tp4") {
        for (const float p : {1.0F, 3.0F}) {
            const double us = time_device_avg_us(device, kOnceWarmup, kOnceMeasure, [&]() {
                (void)ttml::core::clip_grad_norm(params, kNothingToClip, p, /*error_if_nonfinite=*/false);
            });
            g_rows.push_back(Row{.set = set.name, .arm = fmt::format("p{:g}", p), .us = us, .bytes = grad_bytes});
        }
    }
    g_rows.push_back(Row{
        .set = set.name,
        .arm = "composite",
        .us = baseline_us,
        .bytes = 5.0 * grad_bytes,
        .dram_peak = capture_dram_peak(set.name + "/composite", composite),
    });

    state.SetIterationTime(clipped_us / 1e6);
    state.SetLabel(set.name);
    state.counters["NothingToClip_ms"] = nothing_us / 1e3;
    state.counters["Clipped_ms"] = clipped_us / 1e3;
}

void BM_ClipGradNorm(benchmark::State& state) {
    const auto& set = grad_sets().at(static_cast<size_t>(state.range(0)));
    for ([[maybe_unused]] auto _ : state) {
        try {
            run_set(set, state);
        } catch (const std::exception& e) {
            state.SkipWithError(e.what());
        }
    }
}

void print_table() {
    fmt::print(
        "\n| set | arm | ms | GB/s | % of {:g} GB/s | speedup vs composite | host enqueue us | DRAM peak KB |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|\n",
        kPeakGBps);
    for (const auto& row : g_rows) {
        const double gbps = row.bytes / (row.us * 1e-6) / 1e9;
        const std::string speedup =
            row.baseline_us.has_value() ? fmt::format("{:.1f}x", *row.baseline_us / row.us) : "";
        const std::string host = row.host_us.has_value() ? fmt::format("{:.0f}", *row.host_us) : "";
        const std::string dram = row.dram_peak.has_value() ? fmt::format("{:.0f}", *row.dram_peak / 1024.0) : "";
        fmt::print(
            "| {} | {} | {:.2f} | {:.0f} | {:.0f}% | {} | {} | {} |\n",
            row.set,
            row.arm,
            row.us / 1e3,
            gbps,
            100.0 * gbps / kPeakGBps,
            speedup,
            host,
            dram);
    }
    fmt::print(
        "A call whose host enqueue takes longer than its device time is host-bound; scale_pass, clipped minus "
        "nothing_to_clip, then does not measure the device's scale pass.\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        benchmark::Initialize(&argc, argv);
        if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
            return 1;
        }
        ttml::autograd::ctx().open_device(tt::tt_metal::distributed::MeshShape(1, 1));
        auto& device = ttml::autograd::ctx().get_device();
        const auto grid = device.compute_with_storage_grid_size();
        fmt::print(
            "clip_grad_norm benchmark: grid {}x{} ({} cores), {} DRAM channels; warmup={} measure={} repeats={} "
            "(median)\n",
            grid.x,
            grid.y,
            grid.x * grid.y,
            device.num_dram_channels(),
            kNumWarmup,
            kNumMeasure,
            kNumRepeats);

        benchmark::RegisterBenchmark("ClipGradNorm", BM_ClipGradNorm)
            ->DenseRange(0, static_cast<int>(grad_sets().size()) - 1, 1)
            ->Unit(benchmark::kMillisecond)
            ->UseManualTime()
            ->Iterations(1);
        benchmark::RunSpecifiedBenchmarks();
        benchmark::Shutdown();
        ttml::autograd::ctx().close_device();

        print_table();
        return 0;
    } catch (const std::exception& e) {
        fmt::print(stderr, "clip_grad_norm_benchmark failed: {}\n", e.what());
        return 1;
    }
}
