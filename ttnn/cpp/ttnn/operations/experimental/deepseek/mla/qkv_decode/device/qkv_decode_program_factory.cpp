// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One program per chip, on every core of the worker grid:
//
//   phase 1   x @ w_qkv_a: each of the n1 = (q_lora + kv_lora + rope) / 32 output tiles is one [K, 32] weight column,
//             dealt round robin over the cores (1-2 per core at GLM-5.3's 82 on 72). x is read once per core as a
//             1x32-tiled row; each result is a 1x32 tile.
//   gather    every core multicasts each of its 1x32 results into slot t of every core's `row` buffer (64 B, no hub),
//             then increments every core's `arrived` semaphore by its count.
//   phase 2   once all n1 slots are in, from the row:
//             q:  T_q consecutive q tiles per core (2 at GLM-5.3 / TP4's 128). The reader lays q_a's tiles out as
//                 32x32 tiles whose row 0 is the data (the other rows are never read: every result's row 0 depends
//                 only on row 0 of its in0), so the whole epilogue is plain 32x32-tile LLKs:
//                   s   = rsqrt(sum(q_a^2) / q_lora + eps)    matmul(q_a, q_a^T) accumulated, then SFPU
//                   q   = s * (q_a @ w_q_b)                    bcast-scalar multiply
//                   q   = q * cos + (q @ trans_mat) * sin      on each head's trailing rope tiles
//             kv: one kv tile per core, from the end of the grid: the latent's tiles normalized (s_kv, gamma),
//                 the rope tiles rotated; each core writes its 64 B into row cache_pos of the cache.
//   Outputs are row 0 of each tile (2 x 32 B of its two upper faces), written as 64 B pieces of a ROW_MAJOR row.

#include "qkv_decode_device_operation.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tile.hpp>

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

namespace {
using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::ReaderConfigDescriptor;
using tt::tt_metal::SemaphoreDescriptor;
using tt::tt_metal::TileDescriptor;
using tt::tt_metal::WriterConfigDescriptor;

constexpr uint32_t TILE = tt::constants::TILE_WIDTH;
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/deepseek/mla/qkv_decode/device/kernels/";

// Per-core role lists are fixed-size runtime-arg slots.
constexpr uint32_t kMaxP1 = 4;  // phase-1 columns per core
constexpr uint32_t kMaxQ = 4;   // q tiles per core
constexpr uint32_t kMaxKv = 2;  // kv tiles per core

constexpr uint32_t kArrivedSem = 0;

// CB indices (see the kernels).
enum Cb : uint8_t {
    CB_X = 0,          // x row as 1x32 tiles (K / 32)
    CB_W1 = 1,         // phase-1 weight columns, kMaxP1 * Kt 32x32 tiles
    CB_P1_OUT = 2,     // phase-1 results, 1x32
    CB_ROW = 3,        // the gathered row: n1 1x32 tiles, written by every core's multicast
    CB_QA = 4,         // q_a as 32x32 tiles, row 0 the data
    CB_WQB = 5,        // this core's w_q_b columns, q_lora_t * T_q tiles (k-major)
    CB_SCALE_Q = 6,    // s_q in [0][0], fp32
    CB_MM = 7,         // q_a @ w_q_b, fp32
    CB_TMP = 8,        // a tile on its way into RoPE / gamma, fp32
    CB_ROT = 9,        // tmp @ trans_mat, fp32
    CB_A = 10,         // tmp * cos, fp32
    CB_B = 11,         // rot * sin, fp32
    CB_CS = 12,        // cos tiles then sin tiles (rope_t each)
    CB_TRANS = 13,     // trans_mat
    CB_Q_OUT = 14,     // finished q tiles, bf16
    CB_KV = 15,        // the kv tiles (latent then rope) as 32x32 tiles, row 0 the data
    CB_GAMMA = 16,     // this core's kv_gamma tiles
    CB_SCALE_KV = 17,  // s_kv in [0][0], fp32
    CB_KV_OUT = 18,    // finished kv tiles, bf16
    CB_POS = 19,       // cache_pos read scratch
};

CBDescriptor make_cb(
    Cb index, tt::DataFormat format, uint32_t num_tiles, const CoreRangeSet& cores, uint32_t tile_h = TILE) {
    const tt::tt_metal::Tile tile({tile_h, TILE});
    const uint32_t tile_bytes = tile.get_tile_size(format);
    CBDescriptor cb;
    cb.total_size = num_tiles * tile_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index),
        .data_format = format,
        .page_size = tile_bytes,
        .tile = TileDescriptor(tile_h, TILE, false),
    });
    return cb;
}

}  // namespace

tt::tt_metal::ProgramDescriptor QkvDecodeDeviceOperation::create_descriptor(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& outputs) {
    auto* device = t.x.device();
    const uint32_t k_tiles = t.x.logical_shape()[-1] / TILE;
    const uint32_t q_lora_t = a.q_lora_rank / TILE;
    const uint32_t kv_lora_t = a.kv_lora_rank / TILE;
    const uint32_t rope_t = a.rope_dim / TILE;
    const uint32_t kv_t = kv_lora_t + rope_t;
    const uint32_t n1 = q_lora_t + kv_t;
    const uint32_t head_t = a.qk_head_dim / TILE;
    const uint32_t q_tiles = a.num_heads * head_t;

    const auto grid = device->compute_with_storage_grid_size();
    std::vector<CoreCoord> cores;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            cores.emplace_back(x, y);
        }
    }
    const uint32_t n_cores = cores.size();
    const CoreRangeSet all_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    const uint32_t p1_max = tt::div_up(n1, n_cores);
    const uint32_t t_q = tt::div_up(q_tiles, n_cores);
    const uint32_t kv_max = tt::div_up(kv_t, n_cores);
    TT_FATAL(
        p1_max <= kMaxP1 && t_q <= kMaxQ && kv_max <= kMaxKv,
        "mla.qkv_decode: {} columns, {} q tiles and {} kv tiles do not fit {} cores",
        n1,
        q_tiles,
        kv_t,
        n_cores);

    const tt::DataFormat w1_format = tt::tt_metal::datatype_to_dataformat_converter(t.w_qkv_a.dtype());
    const tt::DataFormat wqb_format = tt::tt_metal::datatype_to_dataformat_converter(t.w_q_b.dtype());
    constexpr tt::DataFormat bf16 = tt::DataFormat::Float16_b;
    constexpr tt::DataFormat fp32 = tt::DataFormat::Float32;

    tt::tt_metal::ProgramDescriptor desc;
    desc.cbs = {
        make_cb(CB_X, bf16, k_tiles, all_cores, 1),  make_cb(CB_W1, w1_format, p1_max * k_tiles, all_cores),
        make_cb(CB_P1_OUT, bf16, 2, all_cores, 1),   make_cb(CB_ROW, bf16, n1, all_cores, 1),
        make_cb(CB_QA, bf16, q_lora_t, all_cores),   make_cb(CB_WQB, wqb_format, q_lora_t * t_q, all_cores),
        make_cb(CB_SCALE_Q, fp32, 1, all_cores),     make_cb(CB_MM, fp32, t_q, all_cores),
        make_cb(CB_TMP, fp32, 1, all_cores),         make_cb(CB_ROT, fp32, 1, all_cores),
        make_cb(CB_A, fp32, 1, all_cores),           make_cb(CB_B, fp32, 1, all_cores),
        make_cb(CB_CS, bf16, 2 * rope_t, all_cores), make_cb(CB_TRANS, bf16, 1, all_cores),
        make_cb(CB_Q_OUT, bf16, 2, all_cores),       make_cb(CB_KV, bf16, kv_t, all_cores),
        make_cb(CB_GAMMA, bf16, kv_max, all_cores),  make_cb(CB_SCALE_KV, fp32, 1, all_cores),
        make_cb(CB_KV_OUT, bf16, 2, all_cores),      make_cb(CB_POS, tt::DataFormat::UInt32, 1, all_cores, 1),
    };
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = kArrivedSem, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});

    // Tensor accessors: x, w_qkv_a, w_q_b, kv_gamma, cos, sin, trans_mat, kv_cache, cache_pos, q, q_a.
    auto* q_buf = outputs.at(0).buffer();
    auto* qa_buf = outputs.at(1).buffer();
    const std::vector<tt::tt_metal::Buffer*> buffers = {
        t.x.buffer(),
        t.w_qkv_a.buffer(),
        t.w_q_b.buffer(),
        t.kv_gamma.buffer(),
        t.cos.buffer(),
        t.sin.buffer(),
        t.trans_mat.buffer(),
        t.kv_cache.buffer(),
        t.cache_pos.buffer(),
        q_buf,
        qa_buf};
    std::vector<uint32_t> accessor_args;
    for (const auto* b : buffers) {
        tt::tt_metal::TensorAccessorArgs(*b).append_to(accessor_args);
    }

    const float inv_q = 1.0F / static_cast<float>(a.q_lora_rank);
    const float inv_kv = 1.0F / static_cast<float>(a.kv_lora_rank);
    const KernelDescriptor::NamedCompileTimeArgs named = {
        {"k_tiles", k_tiles},
        {"n1", n1},
        {"q_lora_t", q_lora_t},
        {"kv_lora_t", kv_lora_t},
        {"rope_t", rope_t},
        {"kv_t", kv_t},
        {"head_t", head_t},
        {"t_q", t_q},
        {"q_tiles", q_tiles},
        {"max_p1", kMaxP1},
        {"max_q", kMaxQ},
        {"max_kv", kMaxKv},
        {"n_cores", n_cores},
        {"arrived_sem", kArrivedSem},
        {"inv_q_bits", std::bit_cast<uint32_t>(inv_q)},
        {"inv_kv_bits", std::bit_cast<uint32_t>(inv_kv)},
        {"eps_bits", std::bit_cast<uint32_t>(a.epsilon)},
    };

    KernelDescriptor reader{
        .kernel_source = std::string(kKernelDir) + "reader.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config = ReaderConfigDescriptor{},
    };
    KernelDescriptor writer{
        .kernel_source = std::string(kKernelDir) + "writer.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config = WriterConfigDescriptor{},
    };
    KernelDescriptor compute{
        .kernel_source = std::string(kKernelDir) + "compute.cpp",
        .source_type = KernelDescriptor::SourceType::FILE_PATH,
        .core_ranges = all_cores,
        .compile_time_args = accessor_args,
        .named_compile_time_args = named,
        .config =
            ComputeConfigDescriptor{
                .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .dst_full_sync_en = false,
                .math_approx_mode = false,
            },
    };

    // Roles. Phase-1 column t -> core t % n_cores. q tiles: core i takes [i * t_q, (i + 1) * t_q). kv tile v -> core
    // n_cores - 1 - (v % n_cores), from the end of the grid (the cores past the q tiles, where there are any).
    std::vector<std::vector<uint32_t>> p1(n_cores), kv(n_cores);
    for (uint32_t c = 0; c < n1; ++c) {
        p1[c % n_cores].push_back(c);
    }
    for (uint32_t v = 0; v < kv_t; ++v) {
        kv[n_cores - 1 - (v % n_cores)].push_back(v);
    }

    const CoreCoord mc_start = device->worker_core_from_logical_core({0, 0});
    const CoreCoord mc_end = device->worker_core_from_logical_core({grid.x - 1, grid.y - 1});
    std::vector<uint32_t> core_noc_xy;
    core_noc_xy.reserve(2 * n_cores);
    for (const auto& c : cores) {
        const auto phys = device->worker_core_from_logical_core(c);
        core_noc_xy.push_back(phys.x);
        core_noc_xy.push_back(phys.y);
    }

    for (uint32_t i = 0; i < n_cores; ++i) {
        const uint32_t q_first = std::min(i * t_q, q_tiles);
        const uint32_t num_q = std::min(q_tiles, q_first + t_q) - q_first;
        KernelDescriptor::RTArgList args;
        // Shared prefix: role lists.
        args.push_back(static_cast<uint32_t>(p1[i].size()));
        for (uint32_t s = 0; s < kMaxP1; ++s) {
            args.push_back(s < p1[i].size() ? p1[i][s] : 0u);
        }
        args.push_back(num_q);
        args.push_back(q_first);
        args.push_back(static_cast<uint32_t>(kv[i].size()));
        for (uint32_t s = 0; s < kMaxKv; ++s) {
            args.push_back(s < kv[i].size() ? kv[i][s] : 0u);
        }
        compute.emplace_runtime_args(cores[i], args);

        auto data_args = args;
        for (auto* b : buffers) {
            data_args.push_back(b);
        }
        reader.emplace_runtime_args(cores[i], data_args);

        auto writer_args = data_args;
        writer_args.push_back(static_cast<uint32_t>(mc_start.x));
        writer_args.push_back(static_cast<uint32_t>(mc_start.y));
        writer_args.push_back(static_cast<uint32_t>(mc_end.x));
        writer_args.push_back(static_cast<uint32_t>(mc_end.y));
        for (uint32_t v : core_noc_xy) {
            writer_args.push_back(v);
        }
        writer.emplace_runtime_args(cores[i], writer_args);
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode
