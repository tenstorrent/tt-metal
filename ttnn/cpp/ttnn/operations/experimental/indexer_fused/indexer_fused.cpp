// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "indexer_fused.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/indestructible.hpp>

#include "device/indexer_fused_device_operation.hpp"
#include "device/indexer_fused_program_factory.hpp"
#include "device/kernels/indexer_fused_roles.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental {

namespace {

using namespace operations::experimental::indexer_fused;
using tt::tt_metal::BufferType;
using tt::tt_metal::TensorMemoryLayout;

constexpr const char* kRopeKeys[] = {"cos_matrix", "sin_matrix", "trans_matrix"};

[[noreturn]] void value_error(const std::string& message) { throw std::invalid_argument(message); }

// The value is formatted only when the call is refused: a supported call builds no string.
template <typename Value>
void refuse_unless(bool supported, std::string_view axis, const Value& value, std::string_view allowed) {
    if (!supported) {
        throw UnsupportedAxisValue(
            fmt::format("indexer_fused: {}={} is not supported (supported: {})", axis, value, allowed));
    }
}

// shape == (1, ..., 1, <free_dims any>, *tail): the trailing dims match, the free_dims dims before them may hold
// anything (the cos / sin rows), every dim before those is 1. A stacked tensor (e.g. a per-layer wk) does not pass.
bool shape_is(const ttnn::Shape& shape, const std::vector<uint32_t>& tail, size_t free_dims = 0) {
    if (shape.rank() < tail.size() + free_dims) {
        return false;
    }
    const size_t off = shape.rank() - tail.size();
    for (size_t i = 0; i < tail.size(); ++i) {
        if (shape[off + i] != tail[i]) {
            return false;
        }
    }
    for (size_t i = 0; i + free_dims < off; ++i) {
        if (shape[i] != 1) {
            return false;
        }
    }
    return true;
}

std::string shape_list(const ttnn::Shape& shape) {
    return fmt::format("[{}]", fmt::join(shape.cbegin(), shape.cend(), ", "));
}

bool dram_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return mc.buffer_type() == BufferType::DRAM && mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

// hidden_states may also sit in L1 (e.g. a norm's L1 output): the A reader reads it through a TensorAccessor, which
// takes either bank kind, and the L1 budget starts below the lowest occupied L1 address, so an L1 input is counted.
bool dram_or_l1_interleaved(const Tensor& t) {
    const auto& mc = t.memory_config();
    return (mc.buffer_type() == BufferType::DRAM || mc.buffer_type() == BufferType::L1) &&
           mc.memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

void require_on_mesh(const Tensor& t, const tt::tt_metal::distributed::MeshDevice* mesh, std::string_view name) {
    if (t.device() != mesh) {
        value_error(fmt::format("indexer_fused: {} must be on the mesh of hidden_states", name));
    }
}

// The A writer reads element 0 of each position tensor from its first DRAM page.
void check_positions(
    const tt::tt_metal::distributed::MeshDevice* mesh,
    const Tensor& slot_idx,
    const Tensor& kv_actual_global,
    const Tensor& valid_global) {
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"slot_idx", &slot_idx},
          std::pair<const char*, const Tensor*>{"kv_actual_global", &kv_actual_global},
          std::pair<const char*, const Tensor*>{"valid_global", &valid_global}}) {
        require_on_mesh(*t, mesh, name);
        if (t->dtype() != DataType::UINT32 || t->layout() != Layout::ROW_MAJOR || !dram_interleaved(*t) ||
            t->logical_shape().volume() == 0) {
            value_error(fmt::format("indexer_fused: {} must be a uint32 ROW_MAJOR DRAM interleaved tensor", name));
        }
    }
}

// The positions as the device op takes them: three tensors (checked), or in scalar mode three values and no tensors.
struct Positions {
    std::optional<Tensor> slot, kv, valid;
    bool scalar = false;
    uint32_t slot_value = 0, kv_value = 0, valid_value = 0;
};

struct Resolved {
    IndexerFusedParams params;
    std::shared_ptr<const planner::Plan> plan;
    tt::tt_metal::distributed::MeshDevice* mesh = nullptr;
    std::optional<Tensor> cos, sin, trans;
    Positions positions;
};

Positions resolve_positions(
    const tt::tt_metal::distributed::MeshDevice* mesh,
    const ttnn::experimental::IndexerFusedPosition& slot_idx,
    const ttnn::experimental::IndexerFusedPosition& kv_actual_global,
    const ttnn::experimental::IndexerFusedPosition& valid_global) {
    const int tensors = int(std::holds_alternative<Tensor>(slot_idx)) +
                        int(std::holds_alternative<Tensor>(kv_actual_global)) +
                        int(std::holds_alternative<Tensor>(valid_global));
    if (tensors != 0 && tensors != 3) {
        value_error(
            "indexer_fused: slot_idx, kv_actual_global and valid_global must all be tensors or all ints, not a mix");
    }
    Positions p;
    if (tensors == 3) {
        p.slot = std::get<Tensor>(slot_idx);
        p.kv = std::get<Tensor>(kv_actual_global);
        p.valid = std::get<Tensor>(valid_global);
        check_positions(mesh, *p.slot, *p.kv, *p.valid);
        return p;
    }
    p.scalar = true;
    p.slot_value = std::get<uint32_t>(slot_idx);
    p.kv_value = std::get<uint32_t>(kv_actual_global);
    p.valid_value = std::get<uint32_t>(valid_global);
    if (p.kv_value % tt::constants::TILE_HEIGHT != 0) {
        value_error(fmt::format("indexer_fused: kv_actual_global={} must be a multiple of 32", p.kv_value));
    }
    return p;
}

// Host-int positions with RoPE: SP chip s reads the tile-rows of its table shard from update_rows(kv, S, sp, s) / 32
// on, S / 32 of them (the reader and the qr injector). Both tables must hold the furthest.
void check_rope_rows(const planner::Plan& plan, uint32_t kv, const Tensor& cos, const Tensor& sin) {
    uint32_t need = 0;
    for (uint32_t s = 0; s < plan.sp; ++s) {
        const uint32_t first = ::indexer_fused::update_rows(kv, plan.in.S, plan.sp, s) / tt::constants::TILE_HEIGHT;
        need = std::max(need, first * tt::constants::TILE_HEIGHT + plan.in.S);
    }
    for (const auto& [name, t] : {std::pair<const char*, const Tensor*>{"cos_matrix", &cos}, {"sin_matrix", &sin}}) {
        const uint32_t rows = t->logical_shape()[-2];
        if (rows < need) {
            value_error(fmt::format(
                "indexer_fused: {} has {} rows a chip; kv_actual_global={} reads up to row {}", name, rows, kv, need));
        }
    }
}

// Host-int positions: the writer writes global positions [kv, min(ceil32(valid), kv + sp * S)) at chip-local cache row
// (pos / (sp * S)) * w + pos % w, w = S / G (indexer_fused_writer.cpp). The highest of those rows must be in the cache.
void check_cache_rows(const planner::Plan& plan, uint32_t kv, uint32_t valid, const Tensor& cache) {
    if (kv > valid) {
        value_error(fmt::format("indexer_fused: kv_actual_global={} must not exceed valid_global={}", kv, valid));
    }
    const uint32_t chunk = plan.sp * plan.in.S;
    const uint32_t w = plan.in.S / plan.G;
    const uint32_t end = std::min(::indexer_fused::round_up(valid, tt::constants::TILE_HEIGHT), kv + chunk);
    if (end <= kv) {
        return;
    }
    const auto local_row = [&](uint32_t pos) { return (pos / chunk) * w + pos % w; };
    const uint32_t last = end - 1;
    uint32_t top = local_row(last);
    // Within a chunk the row grows with pos % w: the last position before `last` that ends a w-row slice sits higher.
    const uint32_t back = last % w + 1;
    if (back < w && last >= kv + back) {
        top = std::max(top, local_row(last - back));
    }
    const uint32_t rows = cache.logical_shape()[2];
    if (top >= rows) {
        value_error(fmt::format(
            "indexer_fused: valid_global={} writes chip-local cache row {}, past the index cache's {} rows a chip "
            "(positions [{}, {}))",
            valid,
            top,
            rows,
            kv,
            end));
    }
}

// The ready_semaphore must be this mesh's, in L1 or L1_SMALL, on (at least) the ports the plan puts on row 0: a
// neighbour's port increments it at the same address on this chip's ports.
void check_ready_semaphore(
    const tt::tt_metal::GlobalSemaphore& sem,
    const tt::tt_metal::distributed::MeshDevice* mesh,
    const CoreRangeSet& ports) {
    const auto [cores, type] = sem.attribute_values();
    if (sem.device() != static_cast<const tt::tt_metal::IDevice*>(mesh) ||
        (type != BufferType::L1 && type != BufferType::L1_SMALL) || !cores.contains(ports)) {
        value_error(fmt::format(
            "indexer_fused: ready_semaphore must be a GlobalSemaphore of the mesh of hidden_states, in L1 or L1_SMALL, "
            "on cores covering the ports {} (got {} on {})",
            ports.str(),
            type,
            cores.str()));
    }
}

// Static CBs must end below the lowest occupied L1 address, so the budget runs from the allocator base up to it. The
// blocking is solved per (mesh, call shape) and kept with the free L1 it was solved against: it is re-solved when it no
// longer fits, and when free L1 has grown past that (a blocking solved while L1 was crowded, with more row blocks or
// smaller blocks, would otherwise stay in use after L1 frees up).
planner::Blocking blocking_for(
    tt::tt_metal::distributed::MeshDevice& mesh,
    const planner::PlanInputs& in,
    uint32_t mesh_id,
    std::optional<uint32_t> row_blocks) {
    struct Solved {
        planner::Blocking blocking;
        uint64_t free_l1;  // what it was solved against
    };
    static ttsl::Indestructible<planner::LruCache<Solved>> cache(planner::kCacheCapacity);
    static std::mutex lock;
    // The plan inputs (one list, planner::inputs_key) plus the mesh and the requested row blocks.
    std::vector<uint32_t> key = planner::inputs_key(in);
    key.push_back(mesh_id);
    key.push_back(row_blocks.value_or(0));
    const uint64_t l1_base = mesh.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint64_t l1_end = l1_base + mesh.allocator()->get_bank_size(BufferType::L1);
    const uint64_t l1_top = std::min<uint64_t>(mesh.lowest_occupied_compute_l1_address().value_or(l1_end), l1_end);
    const uint64_t free_l1 = l1_top > l1_base ? l1_top - l1_base : 0;
    const std::lock_guard guard(lock);
    auto& map = cache.get();
    if (const Solved* hit = map.find(key);
        hit != nullptr && free_l1 <= hit->free_l1 && planner::blocking_fits(in, hit->blocking, free_l1)) {
        return hit->blocking;
    }
    const planner::Blocking b = planner::solve_blocking(in, free_l1, row_blocks);
    map.insert(key, Solved{b, free_l1});
    return b;
}

Resolved resolve(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const IndexerFusedPosition& slot_idx,
    const IndexerFusedPosition& kv_actual_global,
    const IndexerFusedPosition& valid_global,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    std::optional<int32_t> num_links,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    std::optional<int32_t> row_blocks,
    const tt::tt_metal::GlobalSemaphore& ready_semaphore,
    const std::optional<Tensor>& projected_q,
    const std::optional<Tensor>& query_rotation,
    std::optional<float> key_limit) {
    if ((sp_axis != 0 && sp_axis != 1) || tp_axis != 1 - sp_axis) {
        value_error(
            fmt::format("indexer_fused: tp_axis must be 1 - sp_axis, got sp_axis={}, tp_axis={}", sp_axis, tp_axis));
    }
    if (projected_q && !rotation) {
        value_error("indexer_fused: projected_q requires a key rotation");
    }
    if (!projected_q && rope_tensors.has_value() != rotation.has_value()) {
        value_error("indexer_fused: rope_tensors and rotation must be given together");
    }
    if (query_rotation && !rope_tensors) {
        value_error("indexer_fused: query_rotation requires rope_tensors");
    }
    if (key_limit) {
        if (!std::isfinite(*key_limit) || *key_limit <= 0.0f) {
            value_error(fmt::format("indexer_fused: key_limit must be positive and finite, got {}", *key_limit));
        }
        if (!rope_tensors || index_kv_cache.dtype() != DataType::BFLOAT4_B) {
            value_error("indexer_fused: key_limit requires rope_tensors and a bfloat4_b index_kv_cache");
        }
    }
    const bool rope = rope_tensors.has_value();

    // device() is null for a host or deallocated tensor.
    if (hidden_states.device() == nullptr) {
        value_error("indexer_fused: hidden_states must be an allocated device tensor");
    }
    auto* mesh = hidden_states.device();
    refuse_unless(mesh->arch() == tt::ARCH::BLACKHOLE, "arch", mesh->arch(), "[BLACKHOLE]");
    Positions positions = resolve_positions(mesh, slot_idx, kv_actual_global, valid_global);
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(
            mesh->arch(),
            ttnn::init_device_compute_kernel_config(
                mesh->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, false, true));
    const auto& mesh_shape = mesh->shape();
    if (mesh_shape.dims() != 2) {
        value_error(fmt::format("indexer_fused: the mesh must be 2D, got {} dims", mesh_shape.dims()));
    }
    const uint32_t G = mesh_shape[tp_axis];
    if (G < 2) {
        value_error(
            fmt::format("indexer_fused: the TP group (mesh axis {}) needs at least 2 devices, got {}", tp_axis, G));
    }
    refuse_unless(hidden_states.dtype() == DataType::BFLOAT16, "dtype", hidden_states.dtype(), "[BFLOAT16]");
    refuse_unless(
        wq_b.dtype() == DataType::BFLOAT8_B || wq_b.dtype() == DataType::BFLOAT16,
        "weight_dtype",
        wq_b.dtype(),
        "[BFLOAT8_B, BFLOAT16]");
    refuse_unless(hidden_states.layout() == Layout::TILE, "layout", hidden_states.layout(), "[TILE]");
    refuse_unless(fp32_dest_acc_en, "fp32_dest_acc_en", fp32_dest_acc_en, "[True]");
    refuse_unless(
        math_fidelity == tt::tt_metal::MathFidelity::HiFi2 || math_fidelity == tt::tt_metal::MathFidelity::HiFi3 ||
            math_fidelity == tt::tt_metal::MathFidelity::HiFi4,
        "math_fidelity",
        static_cast<int>(math_fidelity),
        "[HiFi2, HiFi3, HiFi4]");
    refuse_unless(qr.dtype() == DataType::BFLOAT16, "qr dtype", qr.dtype(), "[BFLOAT16]");
    refuse_unless(weights_proj.dtype() == DataType::BFLOAT16, "weights_proj dtype", weights_proj.dtype(), "[BFLOAT16]");
    refuse_unless(
        k_norm_weight.dtype() == DataType::BFLOAT16, "k_norm_weight dtype", k_norm_weight.dtype(), "[BFLOAT16]");
    refuse_unless(k_norm_bias.dtype() == DataType::BFLOAT16, "k_norm_bias dtype", k_norm_bias.dtype(), "[BFLOAT16]");

    const auto& hs = hidden_states.logical_shape();
    if (hs.rank() != 4 || hs[0] != 1 || hs[1] != 1) {
        value_error(fmt::format("indexer_fused: hidden_states must be (1, 1, S, Hs), got {}", shape_list(hs)));
    }
    const uint32_t S = hs[2];
    const uint32_t Hs = hs[3];
    if (S % (tt::constants::TILE_HEIGHT * G) != 0 || Hs % tt::constants::TILE_WIDTH != 0) {
        value_error(fmt::format(
            "indexer_fused: S={} must split into whole tiles over G={}, Hs={} must be tile-aligned", S, G, Hs));
    }
    const auto& wqb_shape = wq_b.logical_shape();
    if (wqb_shape.rank() < 2 || !shape_is(wqb_shape, {wqb_shape[-2], wqb_shape[-1]})) {
        value_error(
            fmt::format("indexer_fused: wq_b must be (Q, H*128) with leading dims 1, got {}", shape_list(wqb_shape)));
    }
    const uint32_t Q = wqb_shape[-2];
    const uint32_t HD = wqb_shape[-1];
    if ((!projected_q && Q % tt::constants::TILE_WIDTH != 0) ||
        HD % (tt::constants::TILE_WIDTH * planner::kHeadDim) != 0) {
        value_error(
            fmt::format("indexer_fused: wq_b must be (Q, H*128) with H % 32 == 0, got {}", shape_list(wqb_shape)));
    }
    const uint32_t H = HD / planner::kHeadDim;
    // The head-weight projection computes a row's H / 32 tiles as one fp32 DEST subblock.
    refuse_unless(
        H / tt::constants::TILE_WIDTH <= planner::kQSubblockDestLimit,
        "H (head weights)",
        H,
        "H <= 128: a row's H / 32 head-weight tiles in one fp32 DEST subblock");
    if (!rope) {
        // The Q split depends on H only (planner::q_split): refused here, before the fabric and L1 work.
        const uint32_t C = planner::q_split(H, rope).C;
        refuse_unless(
            planner::largest_divisor_le(C, planner::kQSubblockDestLimit) == C,
            "H (NoPE)",
            H,
            "a q row of C <= 4 tiles per Q core, e.g. H <= 64");
    }
    constexpr uint32_t D = planner::kHeadDim;
    const uint32_t Rb = S / (tt::constants::TILE_HEIGHT * G);
    if (row_blocks.has_value() && (*row_blocks < 1 || Rb % static_cast<uint32_t>(*row_blocks) != 0)) {
        value_error(fmt::format(
            "indexer_fused: row_blocks={} must divide the {} tile rows of a TP rank (S / (32 * G))", *row_blocks, Rb));
    }

    struct Expect {
        const char* name;
        const Tensor* tensor;
        std::vector<uint32_t> shape;  // the trailing dims; every leading dim must be 1 (shape_is)
        size_t free_dims = 0;         // dims just before shape that may hold anything
    };
    std::vector<Expect> expect{
        {"qr", &qr, {1, 1, S / G, Q}},
        {"wk", &wk, {Hs, D}},
        {"weights_proj", &weights_proj, {Hs, H}},
    };
    if (projected_q) {
        if (Q != 2 || wq_b.dtype() != DataType::BFLOAT16 || projected_q->dtype() != DataType::BFLOAT16 ||
            !dram_interleaved(*projected_q)) {
            value_error(
                "indexer_fused: projected_q requires BF16 DRAM interleaved queries and BF16 SSMax factors with Q=2");
        }
        if (wk.dtype() != DataType::BFLOAT8_B && wk.dtype() != DataType::BFLOAT16) {
            value_error("indexer_fused: wk must be bfloat8_b or bfloat16");
        }
        expect.push_back({"projected_q", &*projected_q, {1, 1, S / G, HD}});
    }
    Resolved r;
    if (rope) {
        for (const char* key : kRopeKeys) {
            if (!rope_tensors->contains(key)) {
                value_error("indexer_fused: rope_tensors needs cos_matrix, sin_matrix and trans_matrix");
            }
        }
        r.cos = rope_tensors->at("cos_matrix");
        r.sin = rope_tensors->at("sin_matrix");
        r.trans = rope_tensors->at("trans_matrix");
        // cos / sin: (..., kRopeDim), the rotated channels of a row; trans_matrix: the channel-pair swap T, one tile.
        expect.push_back({"cos_matrix", &*r.cos, {planner::kRopeDim}, 1});
        expect.push_back({"sin_matrix", &*r.sin, {planner::kRopeDim}, 1});
        expect.push_back({"trans_matrix", &*r.trans, {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}});
    }
    if (rotation) {
        expect.push_back({"rotation", &*rotation, {D, D}});
        if (query_rotation) {
            expect.push_back({"query_rotation", &*query_rotation, {D, D}});
        }
        for (size_t i = 3; i < expect.size(); ++i) {
            const Tensor& t = *expect[i].tensor;
            if (t.dtype() != DataType::BFLOAT16 || t.layout() != Layout::TILE || !dram_interleaved(t)) {
                value_error(fmt::format("indexer_fused: {} must be bfloat16 TILE DRAM interleaved", expect[i].name));
            }
        }
    }
    for (const auto& e : expect) {
        if (!shape_is(e.tensor->logical_shape(), e.shape, e.free_dims)) {
            value_error(fmt::format(
                "indexer_fused: {} must be [{}{}] with leading dims 1, got {}",
                e.name,
                e.free_dims > 0 ? "rows, " : "",
                fmt::join(e.shape, ", "),
                shape_list(e.tensor->logical_shape())));
        }
    }
    if (!projected_q && wk.dtype() != wq_b.dtype()) {
        value_error("indexer_fused: wk and wq_b must share weight_dtype");
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"k_norm_weight", &k_norm_weight},
          std::pair<const char*, const Tensor*>{"k_norm_bias", &k_norm_bias}}) {
        if (t->layout() != Layout::TILE || !shape_is(t->logical_shape(), {D}) || !dram_interleaved(*t)) {
            value_error(
                fmt::format("indexer_fused: {} must be ({},) (leading dims 1) TILE, DRAM interleaved", name, D));
        }
    }
    const auto& cs = index_kv_cache.logical_shape();
    const bool key_format_ok =
        index_kv_cache.dtype() == DataType::BFLOAT8_B || index_kv_cache.dtype() == DataType::BFLOAT4_B;
    const bool cache_bad_before_div = !key_format_ok || index_kv_cache.layout() != Layout::TILE || cs.rank() != 4 ||
                                      cs[1] != 1 || cs[3] != D || cs[2] % tt::constants::TILE_HEIGHT != 0;
    if (num_layers <= 0) {
        value_error(fmt::format("indexer_fused: num_layers must be positive, got {}", num_layers));
    }
    if (cache_bad_before_div || static_cast<int64_t>(cs[0]) % num_layers != 0 || layer_idx < 0 ||
        layer_idx >= num_layers || index_kv_cache.memory_config().buffer_type() != BufferType::DRAM) {
        value_error(fmt::format(
            "indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128) bfloat8_b or bfloat4_b TILE in DRAM, got {}",
            shape_list(cs)));
    }
    if (!dram_or_l1_interleaved(hidden_states)) {
        value_error("indexer_fused: hidden_states must be interleaved, in DRAM or L1");
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"qr", &qr},
          std::pair<const char*, const Tensor*>{"wk", &wk},
          std::pair<const char*, const Tensor*>{"wq_b", &wq_b},
          std::pair<const char*, const Tensor*>{"weights_proj", &weights_proj}}) {
        if (!dram_interleaved(*t)) {
            value_error(fmt::format("indexer_fused: {} must be DRAM interleaved", name));
        }
    }
    for (const auto& [name, t] :
         {std::pair<const char*, const Tensor*>{"qr", &qr},
          std::pair<const char*, const Tensor*>{"wk", &wk},
          std::pair<const char*, const Tensor*>{"k_norm_weight", &k_norm_weight},
          std::pair<const char*, const Tensor*>{"k_norm_bias", &k_norm_bias},
          std::pair<const char*, const Tensor*>{"wq_b", &wq_b},
          std::pair<const char*, const Tensor*>{"weights_proj", &weights_proj},
          std::pair<const char*, const Tensor*>{"index_kv_cache", &index_kv_cache}}) {
        require_on_mesh(*t, mesh, name);
    }
    for (size_t i = 3; i < expect.size(); ++i) {
        require_on_mesh(*expect[i].tensor, mesh, expect[i].name);
    }
    // The planner and the kernels assume 32 x 32 tiles of 16 x 16 faces in the default order.
    std::vector<std::pair<const char*, const Tensor*>> tiled{
        {"hidden_states", &hidden_states},
        {"qr", &qr},
        {"wk", &wk},
        {"k_norm_weight", &k_norm_weight},
        {"k_norm_bias", &k_norm_bias},
        {"wq_b", &wq_b},
        {"weights_proj", &weights_proj},
        {"index_kv_cache", &index_kv_cache}};
    for (size_t i = 3; i < expect.size(); ++i) {
        tiled.emplace_back(expect[i].name, expect[i].tensor);
    }
    for (const auto& [name, t] : tiled) {
        const tt::tt_metal::Tile& tile = t->tensor_spec().tile();
        if (t->layout() != Layout::TILE || tile != tt::tt_metal::Tile() || tile.get_transpose_within_face() ||
            tile.get_transpose_of_faces()) {
            throw UnsupportedAxisValue(fmt::format(
                "indexer_fused: {} must use the default 32x32 TILE layout (no transpose), got {} {}",
                name,
                t->layout(),
                tile));
        }
    }

    // Everything above checks shapes, dtypes, support and the position form without touching the fabric or L1, so an
    // unsupported call is refused as such; the fabric discovery and the L1 solve (blocking_for) come last.
    const planner::TpFabric tp_fabric = planner::discover_tp_fabric(*mesh, static_cast<uint32_t>(sp_axis));
    const bool ring = tp_fabric.ring;
    const uint32_t l_disc = tp_fabric.links;
    const int64_t links = num_links.has_value() ? *num_links : std::min<int64_t>(l_disc, 2);
    refuse_unless(links == 1 || links == 2, "num_links", links, "[1, 2]");
    if (links > l_disc) {
        value_error(fmt::format("indexer_fused: num_links={} but only {} usable link(s) per hop", links, l_disc));
    }
    r.mesh = mesh;
    r.positions = std::move(positions);
    r.params = IndexerFusedParams{
        .layer_idx = static_cast<uint32_t>(layer_idx),
        .num_layers = static_cast<uint32_t>(num_layers),
        .sp_axis = static_cast<uint32_t>(sp_axis),
        .tp_axis = static_cast<uint32_t>(tp_axis),
        .epsilon = epsilon,
        .key_limit = key_limit,
        .rope = rope,
        .ssmax = projected_q.has_value(),
        .ring = ring,
        .num_links = static_cast<uint32_t>(links),
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .mesh_rows = mesh_shape[0],
        .mesh_cols = mesh_shape[1],
    };
    const planner::PlanInputs inputs =
        plan_inputs_of(r.params, hidden_states, qr, wk, wq_b, weights_proj, k_norm_weight, index_kv_cache);
    const planner::Blocking blocking = blocking_for(
        *mesh,
        inputs,
        static_cast<uint32_t>(mesh->id()),
        row_blocks.has_value() ? std::optional<uint32_t>(static_cast<uint32_t>(*row_blocks)) : std::nullopt);
    r.params.kb_q = blocking.kb_q;
    r.params.rope_rows = blocking.rope_rows;
    r.params.depth_wp = blocking.depth_wp;
    r.params.row_blocks = blocking.row_blocks;
    r.plan = planner::plan_for(inputs, blocking);
    check_ready_semaphore(ready_semaphore, mesh, r.plan->ports_crs);
    r.params.ready_addr = static_cast<uint32_t>(ready_semaphore.address());
    return r;
}

}  // namespace

std::tuple<Tensor, Tensor> indexer_fused(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const IndexerFusedPosition& slot_idx,
    const IndexerFusedPosition& kv_actual_global,
    const IndexerFusedPosition& valid_global,
    const tt::tt_metal::GlobalSemaphore& ready_semaphore,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors,
    const std::optional<Tensor>& rotation,
    std::optional<int32_t> num_links,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors,
    std::optional<int32_t> row_blocks,
    const std::optional<Tensor>& projected_q,
    const std::optional<Tensor>& query_rotation,
    std::optional<float> key_limit) {
    const Resolved r = resolve(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        slot_idx,
        kv_actual_global,
        valid_global,
        layer_idx,
        num_layers,
        sp_axis,
        tp_axis,
        epsilon,
        rope_tensors,
        rotation,
        num_links,
        compute_kernel_config,
        row_blocks,
        ready_semaphore,
        projected_q,
        query_rotation,
        key_limit);
    std::optional<Tensor> q_output;
    std::optional<Tensor> weights_output;
    if (output_tensors.has_value()) {
        if (output_tensors->size() != 2) {
            value_error(fmt::format(
                "indexer_fused: output_tensors must hold 2 entries (q, weights), got {}", output_tensors->size()));
        }
        q_output = (*output_tensors)[0];
        weights_output = (*output_tensors)[1];
    }
    const Positions& positions = r.positions;
    // Host-int positions are checked here; position tensors are read on device, like the chain's metadata.
    if (positions.scalar) {
        const uint32_t users = index_kv_cache.logical_shape()[0] / static_cast<uint32_t>(num_layers);
        if (positions.slot_value >= users) {
            value_error(fmt::format(
                "indexer_fused: slot_idx={} must be below the index cache's {} users", positions.slot_value, users));
        }
        if (r.cos.has_value()) {
            check_rope_rows(*r.plan, positions.kv_value, *r.cos, *r.sin);
        }
        check_cache_rows(*r.plan, positions.kv_value, positions.valid_value, index_kv_cache);
    }
    IndexerFusedParams params = r.params;
    params.pos_scalar = positions.scalar;
    params.slot_value = positions.slot_value;
    params.kv_value = positions.kv_value;
    params.valid_value = positions.valid_value;
    const IndexerFusedInputs inputs{
        .hidden_states = hidden_states,
        .qr = qr,
        .wk = wk,
        .k_norm_weight = k_norm_weight,
        .k_norm_bias = k_norm_bias,
        .wq_b = wq_b,
        .weights_proj = weights_proj,
        .index_kv_cache = index_kv_cache,
        .slot_idx = positions.slot,
        .kv_actual_global = positions.kv,
        .valid_global = positions.valid,
        .cos_matrix = r.cos,
        .sin_matrix = r.sin,
        .trans_matrix = r.trans,
        .rotation = rotation,
        .query_rotation = query_rotation,
        .projected_q = projected_q,
        .q_output = q_output,
        .weights_output = weights_output,
    };
    auto outputs = ttnn::prim::indexer_fused(params, inputs);
    return {outputs[0], outputs[1]};
}

}  // namespace ttnn::experimental
