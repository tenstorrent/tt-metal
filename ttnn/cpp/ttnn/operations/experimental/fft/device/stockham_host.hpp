// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// stockham_host.hpp — Tensor cache + grid helpers shared by the FFT
//                     ProgramSpec factories (single_tile / batched
//                     Stockham, fft_radix_pass).
//
// Provides:
//   * BatchFFTPlan: cached per-(device, sub_N) Tensor pair holding the
//                   batched single-tile Stockham twiddle table.  Built
//                   once on first use of any FFT size by
//                   get_cached_batch_plan() and reused for every
//                   subsequent dispatch to the same length.
//   * pick_batch_grid / max_cores_for_grid / batch_logical_core:
//                   grid-mapping helpers used by every factory to lay work
//                   out across the (grid_x, grid_y) Tensix rectangle.
//   * clear_batch_plan_cache(): registered with
//                   fft_device_cache_clear.hpp so
//                   ttnn.experimental.clear_fft_device_caches() releases
//                   the cached tensors before close_device().
//
// This header does NOT build a Program, own input/output buffers, or hold
// host scratch — the runtime path goes exclusively through the
// ProgramSpec factories in device/*_factory.cpp, which build their
// own program per (dtype, N, B) tuple and bind cached twiddle tensors
// through named TensorParameters.

#pragma once

#include "tt-metalium/workload/legacy/host_api.hpp"
#include "tt-metalium/execution/distributed.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "fft_inner_host.hpp"  // fft_example::{log2u, kTileElems}
#include "ttnn/operations/experimental/fft/device/leak_static_cache.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "tt_stl/assert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fft_stockham {

using fft_example::kTileElems;
using fft_example::log2u;
using tt::tt_metal::distributed::MeshDevice;

// Power-of-two check.
inline bool is_pow2(uint32_t n) { return n != 0 && (n & (n - 1)) == 0; }

// ─── BatchFFTPlan ───────────────────────────────────────────────────────
// Twiddle-only Tensor pair for the batched single-tile Stockham
// radix-2 kernel.  Cached per (device, sub_N) — a single dispatch shape
// re-uses the same twiddle table across every subsequent call.
struct BatchFFTPlan {
    ttnn::Tensor tw_r;
    ttnn::Tensor tw_i;
    std::weak_ptr<MeshDevice> device_weak;
};

struct ZeroImagPlan {
    ttnn::Tensor zero;
    std::weak_ptr<MeshDevice> device_weak;
};

inline std::pair<uint32_t, uint32_t> pick_batch_grid(uint32_t num_cores, uint32_t grid_x) {
    // Search downward from grid_x for the largest divisor of num_cores
    // that is <= grid_x. Guaranteed to terminate at cols=1 in the worst case.
    uint32_t cols = (num_cores < grid_x) ? num_cores : grid_x;
    while (cols > 1 && num_cores % cols != 0) {
        --cols;
    }
    return {cols, num_cores / cols};
}

inline uint32_t max_cores_for_grid(uint32_t grid_x, uint32_t grid_y) {
    uint32_t best = 1;
    for (uint32_t p = 2; p <= grid_x * grid_y; p *= 2) {
        // Is there cols <= grid_x dividing p with p/cols <= grid_y?
        bool ok = false;
        for (uint32_t c = std::min(p, grid_x); c >= 1; --c) {
            if (p % c == 0 && p / c <= grid_y) {
                ok = true;
                break;
            }
        }
        if (ok) {
            best = p;
        }
    }
    return best;
}

inline tt::tt_metal::CoreCoord batch_logical_core(uint32_t c, uint32_t grid_cols) {
    return tt::tt_metal::CoreCoord{c % grid_cols, c / grid_cols};
}

// LOG2_SUB_N tiles per side; tile s holds the stage-s twiddles for a
// single-tile (P=1) radix-2 sub-FFT of length sub_N. Identical to the
// inner kernel's local-stage twiddle layout.
inline std::pair<std::vector<float>, std::vector<float>> batch_twiddles(uint32_t sub_N, uint32_t log2_sub_N) {
    const size_t total = static_cast<size_t>(log2_sub_N) * kTileElems;
    std::vector<float> r(total, 0.0f), i(total, 0.0f);
    const uint32_t num_pairs = sub_N / 2u;

    for (uint32_t s = 0; s < log2_sub_N; ++s) {
        const double M = static_cast<double>(1u << (s + 1));
        const uint32_t stride_mask = (1u << s) - 1u;
        float* tile_r = r.data() + static_cast<size_t>(s) * kTileElems;
        float* tile_i = i.data() + static_cast<size_t>(s) * kTileElems;
        for (uint32_t p = 0; p < num_pairs; ++p) {
            const uint32_t k = p & stride_mask;
            const double angle = -2.0 * M_PI * static_cast<double>(k) / M;
            tile_r[p] = static_cast<float>(std::cos(angle));
            tile_i[p] = static_cast<float>(std::sin(angle));
        }
    }
    return {std::move(r), std::move(i)};
}

// Upload the twiddle table for `sub_N` to two DRAM Tensors on `md`.
// Fp32 internally; the reader kernel expands to bf16 downstream when the
// caller's input is bf16.
inline std::shared_ptr<BatchFFTPlan> make_batch_plan(const std::shared_ptr<MeshDevice>& md, uint32_t sub_N) {
    using namespace tt::tt_metal;
    // batch_twiddles writes sub_N/2 values into each 1024-wide tile. A C assert
    // is compiled out of Release builds, so an oversized sub_N corrupts the heap.
    TT_FATAL(
        is_pow2(sub_N) && sub_N >= 2u && sub_N <= kTileElems,
        "Stockham twiddle table: sub_N={} must be a power of two in [2, {}].",
        sub_N,
        kTileElems);

    auto bp = std::make_shared<BatchFFTPlan>();
    bp->device_weak = md;
    const uint32_t log2_sub_N = log2u(sub_N);

    auto [tw_r_data, tw_i_data] = batch_twiddles(sub_N, log2_sub_N);
    const ttnn::Shape shape{ttsl::SmallVector<uint32_t>{log2_sub_N, kTileElems}};
    const TensorSpec spec(shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    bp->tw_r = ttnn::Tensor::from_vector(std::move(tw_r_data), spec, md.get());
    bp->tw_i = ttnn::Tensor::from_vector(std::move(tw_i_data), spec, md.get());
    return bp;
}

namespace detail {
inline std::unordered_map<uint64_t, std::shared_ptr<BatchFFTPlan>>& batch_plan_cache() {
    return ttnn::experimental::prim::fft_cache::leak_static_map<
        std::unordered_map<uint64_t, std::shared_ptr<BatchFFTPlan>>>();
}
inline std::unordered_map<uint64_t, std::shared_ptr<ZeroImagPlan>>& zero_imag_cache() {
    return ttnn::experimental::prim::fft_cache::leak_static_map<
        std::unordered_map<uint64_t, std::shared_ptr<ZeroImagPlan>>>();
}
// Twiddle table is a function of sub_N only.  Batch size does not affect
// the cache identity (it never did — the old key hashed batch but every
// caller passed batch=1).
inline uint64_t batch_plan_key(MeshDevice* md, uint32_t sub_N) {
    return reinterpret_cast<uint64_t>(md) ^ (uint64_t{sub_N} * 0x9E3779B97F4A7C15ull);
}
inline uint64_t zero_imag_key(MeshDevice* md, tt::tt_metal::DataType dtype, uint32_t batch) {
    return reinterpret_cast<uint64_t>(md) ^ (static_cast<uint64_t>(dtype) * 0x9E3779B97F4A7C15ull) ^
           (static_cast<uint64_t>(batch) * 0xBF58476D1CE4E5B9ull);
}
}  // namespace detail

// Public API preserved for call-site compatibility.  `batch` is accepted
// for source-level compatibility with older factory code but is not part
// of the cache key (the twiddle table only depends on sub_N).
inline std::shared_ptr<BatchFFTPlan> get_cached_batch_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t sub_N, uint32_t /*batch*/ = 1u) {
    const uint64_t key = detail::batch_plan_key(md.get(), sub_N);
    auto& cache = detail::batch_plan_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }
    auto bp = make_batch_plan(md, sub_N);
    cache.emplace(key, bp);
    return bp;
}

// ─── SinglePassLargePlan (multi-tile twiddle, for N in (1024, 8192]) ──
//
// For single-pass-large Stockham (Phase 3+), the full twiddle table has
// N/2 entries per stage.  For N > 1024 this overflows the single-tile
// layout batch_twiddles() uses, so we store (tiles_per_stage) tiles per
// stage instead of 1.
//
//   tiles_per_stage = max(1, N / 2 / kTileElems)
//     N=2048 → 1 tile per stage         (N/2 = 1024 = 1 tile exactly)
//     N=4096 → 2 tiles per stage        (N/2 = 2048 = 2 tiles)
//     N=8192 → 4 tiles per stage        (N/2 = 4096 = 4 tiles)
//
// Shape per component: (log2_N × tiles_per_stage, kTileElems)
// Total DRAM per component (fp32):
//     N=2048 → 11 ×  1 × 4 KB =  44 KB
//     N=4096 → 12 ×  2 × 4 KB =  96 KB
//     N=8192 → 13 ×  4 × 4 KB = 208 KB
struct SinglePassLargePlan {
    ttnn::Tensor tw_r;
    ttnn::Tensor tw_i;
    std::weak_ptr<MeshDevice> device_weak;
};

// Multi-tile Stockham radix-2 twiddle table.  Pure math, no device I/O.
// Writes N/2 twiddles per stage into (tiles_per_stage) contiguous tiles.
// Mathematically identical to batch_twiddles(), just spans multiple tiles
// per stage when N > 1024.
inline std::pair<std::vector<float>, std::vector<float>> single_pass_large_twiddles(
    uint32_t N, uint32_t log2_N) {
    TT_FATAL(
        is_pow2(N) && N > kTileElems && N <= (1u << 13),
        "single_pass_large_twiddles: N={} must be a power of two in (1024, 8192].",
        N);

    const uint32_t num_pairs = N / 2u;
    // ceil(num_pairs / kTileElems); for N in (1024, 8192] always exact.
    const uint32_t tiles_per_stage = (num_pairs + kTileElems - 1u) / kTileElems;
    const size_t stage_elems = static_cast<size_t>(tiles_per_stage) * kTileElems;
    const size_t total = static_cast<size_t>(log2_N) * stage_elems;

    std::vector<float> r(total, 0.0f), i(total, 0.0f);

    for (uint32_t s = 0; s < log2_N; ++s) {
        const double M = static_cast<double>(1u << (s + 1));
        const uint32_t stride_mask = (1u << s) - 1u;
        float* stage_r = r.data() + static_cast<size_t>(s) * stage_elems;
        float* stage_i = i.data() + static_cast<size_t>(s) * stage_elems;
        for (uint32_t p = 0; p < num_pairs; ++p) {
            const uint32_t k = p & stride_mask;
            const double angle = -2.0 * M_PI * static_cast<double>(k) / M;
            stage_r[p] = static_cast<float>(std::cos(angle));
            stage_i[p] = static_cast<float>(std::sin(angle));
        }
    }
    return {std::move(r), std::move(i)};
}

// Upload the multi-tile twiddle table to DRAM.  Mirrors make_batch_plan.
inline std::shared_ptr<SinglePassLargePlan> make_single_pass_large_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t N) {
    using namespace tt::tt_metal;
    TT_FATAL(
        is_pow2(N) && N > kTileElems && N <= (1u << 13),
        "SinglePassLargePlan: N={} must be in (1024, 8192].",
        N);

    auto plan = std::make_shared<SinglePassLargePlan>();
    plan->device_weak = md;
    const uint32_t log2_N = log2u(N);
    const uint32_t tiles_per_stage = (N / 2u) / kTileElems;  // exact in supported range

    auto [tw_r_data, tw_i_data] = single_pass_large_twiddles(N, log2_N);
    const ttnn::Shape shape{ttsl::SmallVector<uint32_t>{log2_N * tiles_per_stage, kTileElems}};
    const TensorSpec spec(
        shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    plan->tw_r = ttnn::Tensor::from_vector(std::move(tw_r_data), spec, md.get());
    plan->tw_i = ttnn::Tensor::from_vector(std::move(tw_i_data), spec, md.get());
    return plan;
}

namespace detail {
inline std::unordered_map<uint64_t, std::shared_ptr<SinglePassLargePlan>>&
single_pass_large_plan_cache() {
    return ttnn::experimental::prim::fft_cache::leak_static_map<
        std::unordered_map<uint64_t, std::shared_ptr<SinglePassLargePlan>>>();
}
inline uint64_t single_pass_large_plan_key(MeshDevice* md, uint32_t N) {
    return reinterpret_cast<uint64_t>(md) ^ (uint64_t{N} * 0xA24BAED4963EE407ull);
}
}  // namespace detail

inline std::shared_ptr<SinglePassLargePlan> get_cached_single_pass_large_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t N) {
    const uint64_t key = detail::single_pass_large_plan_key(md.get(), N);
    auto& cache = detail::single_pass_large_plan_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }
    auto plan = make_single_pass_large_plan(md, N);
    cache.emplace(key, plan);
    return plan;
}

inline std::shared_ptr<ZeroImagPlan> get_cached_zero_imag(
    const std::shared_ptr<MeshDevice>& md, tt::tt_metal::DataType dtype, uint32_t batch) {
    using namespace tt::tt_metal;
    const uint64_t key = detail::zero_imag_key(md.get(), dtype, batch);
    auto& cache = detail::zero_imag_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }

    auto plan = std::make_shared<ZeroImagPlan>();
    plan->device_weak = md;
    const ttnn::Shape shape{ttsl::SmallVector<uint32_t>{batch, kTileElems}};
    const TensorSpec spec(shape, TensorLayout(dtype, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    if (dtype == DataType::BFLOAT16) {
        plan->zero = ttnn::Tensor::from_vector(
            std::vector<bfloat16>(static_cast<size_t>(batch) * kTileElems, bfloat16(0.0f)), spec, md.get());
    } else {
        plan->zero = ttnn::Tensor::from_vector(std::vector<float>(static_cast<size_t>(batch) * kTileElems, 0.0f), spec, md.get());
    }
    cache.emplace(key, plan);
    return plan;
}

// Variant for N != kTileElems (used by the single-pass-large path, where
// the imag input must be shape-matched to the (B, N) real input and
// N ∈ (1024, 8192]).  Shares the zero_imag_cache above by mixing N into
// the key; leak_static_map<T> returns ONE static map per type T, so a
// second ZeroImagPlan cache would alias the first.  N=kTileElems paths
// keep their existing key (N-less hash via the legacy key function).
namespace detail {
inline uint64_t zero_imag_n_key(MeshDevice* md, tt::tt_metal::DataType dtype, uint32_t batch, uint32_t N) {
    return reinterpret_cast<uint64_t>(md) ^ (static_cast<uint64_t>(dtype) * 0x9E3779B97F4A7C15ull) ^
           (static_cast<uint64_t>(batch) * 0xBF58476D1CE4E5B9ull) ^
           (static_cast<uint64_t>(N) * 0x94D049BB133111EBull);
}
}  // namespace detail

inline std::shared_ptr<ZeroImagPlan> get_cached_zero_imag_n(
    const std::shared_ptr<MeshDevice>& md, tt::tt_metal::DataType dtype, uint32_t batch, uint32_t N) {
    using namespace tt::tt_metal;
    const uint64_t key = detail::zero_imag_n_key(md.get(), dtype, batch, N);
    auto& cache = detail::zero_imag_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }

    auto plan = std::make_shared<ZeroImagPlan>();
    plan->device_weak = md;
    const ttnn::Shape shape{ttsl::SmallVector<uint32_t>{batch, N}};
    const TensorSpec spec(shape, TensorLayout(dtype, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    const size_t total = static_cast<size_t>(batch) * N;
    if (dtype == DataType::BFLOAT16) {
        plan->zero = ttnn::Tensor::from_vector(std::vector<bfloat16>(total, bfloat16(0.0f)), spec, md.get());
    } else {
        plan->zero = ttnn::Tensor::from_vector(std::vector<float>(total, 0.0f), spec, md.get());
    }
    cache.emplace(key, plan);
    return plan;
}

// ── Radix-4 twiddle table (Phase 2e) ────────────────────────────────────
//
// For the radix-4 Stockham path, the fused-r4 butterfly per-stage needs
// THREE twiddle vectors instead of one:
//
//   For r4 stage q (q = 0..log4(N)-1), stride S = 4^q, k ∈ [0, S):
//     w_half[k]    = exp(-pi i k / S)            — twiddle of 2nd r2 substage
//     w_quarter[k] = exp(-pi i k / (2S))         — twiddle of 1st r2 substage
//     w_q_nj[k]    = w_quarter[k] * (-j)         — folded (k+S) twiddle
//
// Verified bit-identical to numpy.fft.fft in
//   tests/ttnn/unit_tests/operations/experimental/fft/test_radix4_reference.py
//
// Storage layout per component (w_half, w_quarter, w_q_nj kept as separate
// tensors to match the existing tw_r / tw_i pattern):
//
//   shape = (num_r4_stages * tiles_per_stage, kTileElems)
//   where tiles_per_stage = ceil((N/4) / kTileElems)
//
//   For N in (1024, 8192]:
//     N=2048 → num_r4=5 (log2=11 odd → r2 cleanup needed), tiles_per_stage=1
//     N=4096 → num_r4=6 (log2=12 even), tiles_per_stage=1 (N/4 = 1024)
//     N=8192 → num_r4=6 (log2=13 odd → r2 cleanup needed), tiles_per_stage=2
//
// Per butterfly storage (across all r4 stages, for one length N): the sum
// of 4^q for q=0..num_r4-1 = (4^num_r4 - 1)/3 unique twiddles per component.
// At N=4096 that's 1365 unique values per component, stored per-stage as
// S values packed into (tiles_per_stage) tiles.
//
// The r2-cleanup stage (when log2(N) is odd) reuses the EXISTING
// single_pass_large_twiddles layout for its one stage, indexed by
// stage = num_r4_stages * 2 (the equivalent r2 stage index).  Rather than
// duplicate, the factory can construct an r2 cleanup twiddle vector of
// length N/2 and pass it alongside the r4 twiddles.

struct Radix4TwiddlesPlan {
    ttnn::Tensor w_half_r;
    ttnn::Tensor w_half_i;
    ttnn::Tensor w_quarter_r;
    ttnn::Tensor w_quarter_i;
    ttnn::Tensor w_q_nj_r;
    ttnn::Tensor w_q_nj_i;
    // Present only when log2(N) is odd (N ∈ {2048, 8192, ..}):
    ttnn::Tensor r2_cleanup_tw_r;
    ttnn::Tensor r2_cleanup_tw_i;
    bool has_r2_cleanup = false;
    std::weak_ptr<MeshDevice> device_weak;
};

// Pure math: generate the 3 twiddle vectors for all r4 stages of length N,
// in the TILE-REPLICATED layout used by the 4-tile batched r4 reader.
//
// Layout: one 1024-element tile per component per r4 stage.  The tile is
// filled with w[i % S] for i in [0, 1024), which is exactly what the reader
// needs when it packs 4 tiles × 256 butterflies into each X0..X3 CB.
//
// Per butterfly at position bfly_idx in the packed X CB (bfly_idx in [0, 1024)):
//   - bfly_idx_in_tile = bfly_idx % 256  (which of the 256 bflys in this tile)
//   - k = bfly_idx_in_tile % S           (position within the stride-S group)
//   - Since S ∈ {1, 4, 16, 64, 256} divides 256, k = bfly_idx % S also holds.
//
// So twiddle_tile[i] = w[i % S] is the universal formula for in-tile stages.
// For the cross-tile stage at S = kTileElems (1024), i % S = i, so the tile
// is just the raw w[0..1023] vector.
//
// Total DRAM per component: num_r4_stages * kTileBytesFp32 (= 20 KB at N=4096,
// 24 KB at N=8192).
struct Radix4TwiddleData {
    std::vector<float> w_half_r, w_half_i;
    std::vector<float> w_quarter_r, w_quarter_i;
    std::vector<float> w_q_nj_r, w_q_nj_i;
    std::vector<float> r2_cleanup_r;   // empty when log2(N) even
    std::vector<float> r2_cleanup_i;
    uint32_t num_r4_stages = 0;
    uint32_t tiles_per_stage = 1;      // 1 tile per stage in tile-replicated layout
    bool has_r2_cleanup = false;
};

inline Radix4TwiddleData radix4_twiddles(uint32_t N) {
    TT_FATAL(
        is_pow2(N) && N >= 4u && N <= (1u << 14),
        "radix4_twiddles: N={} must be a pow-2 in [4, 16384].",
        N);
    const uint32_t log2_N = log2u(N);
    const uint32_t num_r4 = log2_N / 2u;
    const bool has_r2 = (log2_N & 1u) == 1u;
    // Tile-replicated layout: exactly 1 tile per stage per component.  The
    // largest in-tile stage has S = kTileElems/4 = 256, and the cross-tile
    // stage has S = kTileElems = 1024 — both fit in a single 1024-slot tile.
    const uint32_t tiles_per_stage = 1u;
    const size_t stage_elems = kTileElems;
    const size_t total = static_cast<size_t>(num_r4) * stage_elems;

    Radix4TwiddleData out;
    out.num_r4_stages = num_r4;
    out.tiles_per_stage = tiles_per_stage;
    out.has_r2_cleanup = has_r2;
    out.w_half_r.assign(total, 0.0f);
    out.w_half_i.assign(total, 0.0f);
    out.w_quarter_r.assign(total, 0.0f);
    out.w_quarter_i.assign(total, 0.0f);
    out.w_q_nj_r.assign(total, 0.0f);
    out.w_q_nj_i.assign(total, 0.0f);

    for (uint32_t q = 0; q < num_r4; ++q) {
        const uint32_t S = 1u << (2u * q);
        float* wh_r = out.w_half_r.data()    + static_cast<size_t>(q) * stage_elems;
        float* wh_i = out.w_half_i.data()    + static_cast<size_t>(q) * stage_elems;
        float* wq_r = out.w_quarter_r.data() + static_cast<size_t>(q) * stage_elems;
        float* wq_i = out.w_quarter_i.data() + static_cast<size_t>(q) * stage_elems;
        float* wn_r = out.w_q_nj_r.data()    + static_cast<size_t>(q) * stage_elems;
        float* wn_i = out.w_q_nj_i.data()    + static_cast<size_t>(q) * stage_elems;
        // Fill all 1024 tile slots with w[i % S] — the replicated pattern
        // the 4-tile-batched reader consumes.
        for (uint32_t i = 0; i < kTileElems; ++i) {
            const uint32_t k = i & (S - 1u);  // = i % S since S is pow-2
            double wh_ang = (S == 1u) ? 0.0 : (-M_PI * static_cast<double>(k) / static_cast<double>(S));
            wh_r[i] = static_cast<float>(std::cos(wh_ang));
            wh_i[i] = static_cast<float>(std::sin(wh_ang));
            double wq_ang = -M_PI * static_cast<double>(k) / (2.0 * static_cast<double>(S));
            double wq_c = std::cos(wq_ang);
            double wq_s = std::sin(wq_ang);
            wq_r[i] = static_cast<float>(wq_c);
            wq_i[i] = static_cast<float>(wq_s);
            wn_r[i] = static_cast<float>(wq_s);
            wn_i[i] = static_cast<float>(-wq_c);
        }
    }

    if (has_r2) {
        // r2 cleanup stage at stride = N/2 (= 2^(log2_N - 1)).
        // Twiddle: exp(-2 pi i k / N) for k in [0, N/2).
        // Stored tile-padded to the next multiple of kTileElems (by make_ plan).
        const uint32_t stride_r2 = N / 2u;
        out.r2_cleanup_r.assign(stride_r2, 0.0f);
        out.r2_cleanup_i.assign(stride_r2, 0.0f);
        for (uint32_t k = 0; k < stride_r2; ++k) {
            double ang = -2.0 * M_PI * static_cast<double>(k) / static_cast<double>(N);
            out.r2_cleanup_r[k] = static_cast<float>(std::cos(ang));
            out.r2_cleanup_i[k] = static_cast<float>(std::sin(ang));
        }
    }

    return out;
}

inline std::shared_ptr<Radix4TwiddlesPlan> make_radix4_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t N) {
    using namespace tt::tt_metal;
    auto plan = std::make_shared<Radix4TwiddlesPlan>();
    plan->device_weak = md;

    auto data = radix4_twiddles(N);
    plan->has_r2_cleanup = data.has_r2_cleanup;

    const ttnn::Shape shape{
        ttsl::SmallVector<uint32_t>{data.num_r4_stages * data.tiles_per_stage, kTileElems}};
    const TensorSpec spec(
        shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));

    plan->w_half_r    = ttnn::Tensor::from_vector(std::move(data.w_half_r),    spec, md.get());
    plan->w_half_i    = ttnn::Tensor::from_vector(std::move(data.w_half_i),    spec, md.get());
    plan->w_quarter_r = ttnn::Tensor::from_vector(std::move(data.w_quarter_r), spec, md.get());
    plan->w_quarter_i = ttnn::Tensor::from_vector(std::move(data.w_quarter_i), spec, md.get());
    plan->w_q_nj_r    = ttnn::Tensor::from_vector(std::move(data.w_q_nj_r),    spec, md.get());
    plan->w_q_nj_i    = ttnn::Tensor::from_vector(std::move(data.w_q_nj_i),    spec, md.get());

    if (data.has_r2_cleanup) {
        // r2 cleanup twiddle: N/2 values, padded to next multiple of kTileElems.
        const uint32_t stride_r2 = N / 2u;
        const uint32_t r2_tiles = (stride_r2 + kTileElems - 1u) / kTileElems;
        const ttnn::Shape r2_shape{ttsl::SmallVector<uint32_t>{r2_tiles, kTileElems}};
        const TensorSpec r2_spec(
            r2_shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
        // Pad up to the tile boundary.
        data.r2_cleanup_r.resize(static_cast<size_t>(r2_tiles) * kTileElems, 0.0f);
        data.r2_cleanup_i.resize(static_cast<size_t>(r2_tiles) * kTileElems, 0.0f);
        plan->r2_cleanup_tw_r = ttnn::Tensor::from_vector(std::move(data.r2_cleanup_r), r2_spec, md.get());
        plan->r2_cleanup_tw_i = ttnn::Tensor::from_vector(std::move(data.r2_cleanup_i), r2_spec, md.get());
    }

    return plan;
}

namespace detail {
inline std::unordered_map<uint64_t, std::shared_ptr<Radix4TwiddlesPlan>>&
radix4_plan_cache() {
    return ttnn::experimental::prim::fft_cache::leak_static_map<
        std::unordered_map<uint64_t, std::shared_ptr<Radix4TwiddlesPlan>>>();
}
inline uint64_t radix4_plan_key(MeshDevice* md, uint32_t N) {
    return reinterpret_cast<uint64_t>(md) ^ (static_cast<uint64_t>(N) * 0xD6E8FEB86659FD93ull);
}
}  // namespace detail

inline std::shared_ptr<Radix4TwiddlesPlan> get_cached_radix4_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t N) {
    const uint64_t key = detail::radix4_plan_key(md.get(), N);
    auto& cache = detail::radix4_plan_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }
    auto plan = make_radix4_plan(md, N);
    cache.emplace(key, plan);
    return plan;
}

// ── rfft outer unscramble twiddles ──────────────────────────────────────
// For the half-length rfft trick: after running the inner length-(N/2)
// complex FFT, the unscramble step needs outer twiddles
//
//     W[k] = exp(-2πik / N_logical),   k ∈ [0, N_inner)
//
// where N_inner = N_logical/2.  One tile of (N_inner) fp32 values per
// component (real + imag), reused across all batch rows handled by a core.
//
// Shape per component: (num_tiles_inner, kTileElems) ROW_MAJOR fp32
// Total DRAM per component (fp32):
//     N_logical = 2048 → N_inner = 1024 →  4 KB
//     N_logical = 4096 → N_inner = 2048 →  8 KB
//     N_logical = 8192 → N_inner = 4096 → 16 KB
struct OuterRfftTwiddlesPlan {
    ttnn::Tensor outer_tw_r;
    ttnn::Tensor outer_tw_i;
    std::weak_ptr<MeshDevice> device_weak;
};

// Pure math: generates W[k] = exp(-2πik / N_logical), k ∈ [0, N_inner).
inline std::pair<std::vector<float>, std::vector<float>> outer_rfft_twiddles(
    uint32_t N_logical) {
    TT_FATAL(
        is_pow2(N_logical) && N_logical >= 2u * kTileElems && N_logical <= (1u << 14),
        "outer_rfft_twiddles: N_logical={} must be pow-2 in [2048, 16384].",
        N_logical);
    const uint32_t N_inner = N_logical / 2u;
    std::vector<float> r(N_inner), i(N_inner);
    const double denom = static_cast<double>(N_logical);
    for (uint32_t k = 0; k < N_inner; ++k) {
        const double angle = -2.0 * M_PI * static_cast<double>(k) / denom;
        r[k] = static_cast<float>(std::cos(angle));
        i[k] = static_cast<float>(std::sin(angle));
    }
    return {std::move(r), std::move(i)};
}

inline std::shared_ptr<OuterRfftTwiddlesPlan> make_outer_rfft_twiddles_plan(
    const std::shared_ptr<MeshDevice>& md, uint32_t N_logical) {
    using namespace tt::tt_metal;
    auto plan = std::make_shared<OuterRfftTwiddlesPlan>();
    plan->device_weak = md;
    const uint32_t N_inner = N_logical / 2u;
    auto [r_data, i_data] = outer_rfft_twiddles(N_logical);
    // Store as (num_tiles_inner, kTileElems) so the reader/writer can do
    // page-aligned DMA using the same TensorAccessor pattern as SPL twiddles.
    const uint32_t num_tiles_inner = N_inner / kTileElems;
    const ttnn::Shape shape{ttsl::SmallVector<uint32_t>{num_tiles_inner, kTileElems}};
    const TensorSpec spec(
        shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    plan->outer_tw_r = ttnn::Tensor::from_vector(std::move(r_data), spec, md.get());
    plan->outer_tw_i = ttnn::Tensor::from_vector(std::move(i_data), spec, md.get());
    return plan;
}

namespace detail {
inline std::unordered_map<uint64_t, std::shared_ptr<OuterRfftTwiddlesPlan>>&
outer_rfft_twiddles_cache() {
    return ttnn::experimental::prim::fft_cache::leak_static_map<
        std::unordered_map<uint64_t, std::shared_ptr<OuterRfftTwiddlesPlan>>>();
}
inline uint64_t outer_rfft_twiddles_key(MeshDevice* md, uint32_t N_logical) {
    return reinterpret_cast<uint64_t>(md) ^ (static_cast<uint64_t>(N_logical) * 0xC2B2AE3D27D4EB4Full);
}
}  // namespace detail

inline std::shared_ptr<OuterRfftTwiddlesPlan> get_cached_outer_rfft_twiddles(
    const std::shared_ptr<MeshDevice>& md, uint32_t N_logical) {
    const uint64_t key = detail::outer_rfft_twiddles_key(md.get(), N_logical);
    auto& cache = detail::outer_rfft_twiddles_cache();
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->device_weak.lock()) {
            return it->second;
        }
        cache.erase(it);
    }
    auto plan = make_outer_rfft_twiddles_plan(md, N_logical);
    cache.emplace(key, plan);
    return plan;
}

inline void clear_batch_plan_cache() {
    detail::batch_plan_cache().clear();
    detail::zero_imag_cache().clear();  // also covers zero_imag_n (shared cache)
    detail::single_pass_large_plan_cache().clear();
    detail::outer_rfft_twiddles_cache().clear();
    detail::radix4_plan_cache().clear();
}

}  // namespace fft_stockham
