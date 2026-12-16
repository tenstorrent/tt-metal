// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NWT R1 (DESIGN.md §2.43 R1): sparse_matmul (MoE experts) with ttnn.sparse_matmul's semantics, planned by
// cost2d::plan_sparse and run by mm2d's sparse program (build_sparse_program: every core its own readers, the item
// list built on device from the mask or the index row). No conversion: the activation, the expert weights [1, E, K, N],
// the mask / indices and the output are read and written as they are.

#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/mesh/allocator.hpp>)
#include <tt-metalium/mesh/allocator.hpp>
#else
#include <tt-metalium/allocator.hpp>
#endif

#include "automatmul.hpp"
#include "native_matmul.hpp"
#include "device/amm_hw.hpp"
#include "device/automatmul_device_operation.hpp"
#include "device/model/call_path.hpp"
#include "device/model/planner.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn::experimental::automatmul {

namespace {

namespace prim = ttnn::experimental::prim::automatmul;
namespace cost = prim::cost;

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("automatmul sparse_matmul: " + why); }

uint64_t vol(const ttnn::Shape& s, int from, int to) {  // product of dims [from, to) (negative: from the end)
    const int r = int(s.rank());
    from = from < 0 ? r + from : from;
    to = to < 0 ? r + to : to;
    uint64_t v = 1;
    for (int i = std::max(0, from); i < std::min(r, to); ++i) {
        v *= s[i];
    }
    return v;
}

bool interleaved(const tt::tt_metal::MemoryConfig& mc) {
    return mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
}

// tt-metal's compute_sparse_matmul_output_shape (sparse_matmul_device_operation.cpp): B's batch dims inner, A's outer;
// none of A's when A is sparse together with B, none of B's when only A is; indexed: B's group axis is k long
ttnn::Shape expanded_shape(const ttnn::Shape& sa, const ttnn::Shape& sb, bool as, bool bs, std::optional<uint32_t> k) {
    const uint32_t ar = sa.rank(), br = sb.rank();
    const uint32_t abd = ((as && bs) || ar <= 2) ? 0 : ar - 2;
    const uint32_t bbd = ((as && !bs) || br <= 2) ? 0 : br - 2;
    std::vector<uint32_t> d(abd + bbd + 2, 0);
    const uint32_t r = d.size();
    d[r - 2] = sa[-2];
    d[r - 1] = sb[-1];
    for (uint32_t i = 0; i < bbd; ++i) {
        d[r - 3 - i] = sb[int(br) - 3 - int(i)];
    }
    for (uint32_t i = 0; i < abd; ++i) {
        d[r - 3 - bbd - i] = sa[int(ar) - 3 - int(i)];
    }
    if (k) {
        d[r - 3] = *k;
    }
    return ttnn::Shape(ttsl::Span<const uint32_t>(d.data(), d.size()));
}

// a plan per call signature (planning is ~0.1 ms, but a decode loop calls the same signature every step)
using PKey = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, uint32_t, bool,
                        bool, uint8_t, uint8_t, uint64_t, uint32_t>;
std::mutex g_mu;
std::map<PKey, std::optional<cost::PlanC>> g_plans;

}  // namespace

Tensor sparse_matmul(
    const Tensor& a,
    const Tensor& b,
    const std::shared_ptr<const prim::WeightLayout>& layout,
    const std::optional<Tensor>& sparsity,
    const std::optional<Tensor>& indices,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::string& kernel_dir,
    bool arg_tables) {
    const prim::WeightLayout& w = *layout;
    if (!is_input_a_sparse && !is_input_b_sparse) {
        refuse("needs is_input_a_sparse or is_input_b_sparse (as ttnn.sparse_matmul)");
    }
    // the activation: TILE 32x32, interleaved, a float dtype the batched in0 sender reads
    if (a.layout() != tt::tt_metal::Layout::TILE || a.tensor_spec().tile().get_height() != 32 ||
        a.tensor_spec().tile().get_width() != 32) {
        refuse("a must be TILE 32x32 (tt-metal's sparse_matmul program reads 32x32 tiles)");
    }
    if (!interleaved(a.memory_config())) {
        refuse("a must be interleaved (DRAM or L1), as tt-metal's sparse_matmul reads it");
    }
    const prim::Dt idt = dt_of(a.dtype());
    if (idt == prim::Dt::BF4) {
        refuse("a bfloat4_b activation is not read by the in0 sender");
    }
    // the expert weights: [..., E, K, N], E its only batch dimension (the layout's batch)
    const auto& sa = a.logical_shape();
    const auto& sb = b.logical_shape();
    if (sb.rank() < 3 || vol(sb, 0, -2) != sb[-3] || w.batch != sb[-3]) {
        refuse("b must be [..., E, K, N] with E its only batch dimension, read in place as a batched weight");
    }
    if (w.trb || w.ttr || w.pairs || !w.il) {
        refuse("b must be a plain [1, E, K, N] TILE weight in natural 32x32 tiles");
    }
    const uint32_t E = sb[-3];
    const uint32_t M = sa[-2];
    if ((sa[-1] + 31) / 32 != w.Kt) {
        refuse("a's K (" + std::to_string(sa[-1]) + ") does not match b's (" + std::to_string(w.K) + ")");
    }
    const uint64_t Ab = vol(sa, 0, -2);
    prim::AutomatmulSparse sp;
    sp.E = E;
    std::optional<uint32_t> k_ids;
    const Tensor* side = nullptr;
    if (indices.has_value()) {
        // indexed: one ROW_MAJOR UINT16 stick of k expert ids (tt-metal: b sparse; nnz must not be given)
        const Tensor& ix = *indices;
        if (!is_input_b_sparse) {
            refuse("indices need is_input_b_sparse=True (as ttnn.sparse_matmul)");
        }
        if (nnz.has_value()) {
            refuse("nnz must not be given with indices (as ttnn.sparse_matmul)");
        }
        if (ix.layout() != tt::tt_metal::Layout::ROW_MAJOR || ix.dtype() != tt::tt_metal::DataType::UINT16 ||
            ix.logical_shape()[-1] != ix.logical_volume() || !interleaved(ix.memory_config())) {
            refuse("indices must be one interleaved ROW_MAJOR UINT16 stick (as ttnn.sparse_matmul)");
        }
        const uint32_t k = ix.logical_volume();
        if (k == 0 || k > E) {
            refuse("indices length " + std::to_string(k) + " must be in [1, E = " + std::to_string(E) + "]");
        }
        if (is_input_a_sparse ? Ab != k : Ab != 1) {
            refuse(is_input_a_sparse ? "with indices and is_input_a_sparse, a must hold one batch per index"
                                     : "with indices, a must have one batch (the activation every slot reads)");
        }
        sp.T = k;
        sp.k = k;
        sp.a_sparse = is_input_a_sparse;
        sp.D0 = is_input_a_sparse ? 1 : 0;
        sp.pages = 1;
        sp.page_bytes = k * 2;
        k_ids = k;
        side = &ix;
    } else {
        if (!sparsity.has_value()) {
            refuse("needs sparsity (or indices)");
        }
        const Tensor& m = *sparsity;
        if (m.layout() != tt::tt_metal::Layout::ROW_MAJOR || m.dtype() != tt::tt_metal::DataType::BFLOAT16 ||
            !interleaved(m.memory_config()) || m.logical_shape()[-1] != E) {
            refuse("sparsity must be interleaved ROW_MAJOR bfloat16 with E entries per row (as ttnn.sparse_matmul)");
        }
        const uint64_t T = is_input_a_sparse ? Ab : Ab * E;
        if (is_input_a_sparse && (sa.rank() < 3 || sa[-3] != E)) {
            refuse("is_input_a_sparse: a must be [..., E, M, K] (one batch per expert)");
        }
        if (m.logical_volume() != T) {
            refuse("sparsity has " + std::to_string(m.logical_volume()) + " entries, the item space " +
                   std::to_string(T));
        }
        if (T >= 65536) {
            refuse("more than 65535 items");
        }
        sp.T = uint32_t(T);
        sp.D0 = is_input_a_sparse ? 1 : E;
        sp.pages = uint32_t(T / E);
        sp.page_bytes = E * 2;
        if (nnz.has_value() && (*nnz == 0 || *nnz > T)) {
            refuse("nnz " + std::to_string(*nnz) + " must be in [1, " + std::to_string(T) + "]");
        }
        side = &m;
    }
    // the output: expanded (the inactive slots zero), indexed (k slots), or a caller's compact [1, nnz, M, N]
    const prim::Dt odt = dtype.has_value() ? dt_of(*dtype) : idt;
    const auto exp_shape = expanded_shape(sa, sb, is_input_a_sparse, is_input_b_sparse, k_ids);
    const ttnn::Shape compact{1u, nnz.value_or(0), M, sb[-1]};
    tt::tt_metal::MemoryConfig omc = memory_config.value_or(tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    if (output.has_value()) {
        omc = output->memory_config();
        const auto& so = output->logical_shape();
        if (so == compact && nnz.has_value() && !k_ids) {
            sp.cap = *nnz;
        } else if (so != exp_shape) {
            refuse("the output tensor's shape must be the expanded / indexed shape or [1, nnz, M, N] with nnz");
        }
        if (output->layout() != tt::tt_metal::Layout::TILE || output->tensor_spec().tile().get_height() != 32 ||
            output->tensor_spec().tile().get_width() != 32 || dt_of(output->dtype()) != odt) {
            refuse("the output tensor must be TILE 32x32 of the call's dtype");
        }
    }
    if (!interleaved(omc)) {
        refuse("the output must be interleaved (DRAM or L1), as tt-metal's sparse_matmul writes it");
    }
    sp.zero_fill = !k_ids && sp.cap == 0;
    const bool in_l1 = a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    const bool out_l1 = omc.buffer_type() == tt::tt_metal::BufferType::L1;
    const ttnn::Shape oshape = sp.cap ? compact : exp_shape;
    const uint32_t Mt = (M + 31) / 32;
    // the plan (cached per signature)
    cost::CostEpi epi;
    epi.odt = odt;
    epi.idt = idt;
    auto* dev = a.device();
    uint32_t out_pb = 0;
    if (!output.has_value() && out_l1) {  // an L1 output about to be allocated lowers every bank (as plan_entry)
        const uint32_t banks = dev->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
        const uint64_t tiles = vol(oshape, 0, -2) * Mt * w.Nt;
        out_pb = uint32_t((tiles + banks - 1) / banks) * prim::hw::out_tile_bytes(32, odt);
    }
    const auto room = cost::call_cb_room(cost::cb_room_from_allocator(dev, out_pb));
    const PKey key{w.content_hash(), Mt, sp.T, sp.E, sp.D0, sp.k, nnz.value_or(0), sp.zero_fill, sp.a_sparse, sp.cap,
                   in_l1, out_l1, uint8_t(odt), uint8_t(idt), uint64_t(room.value_or(0)) + (room ? 1ULL << 40 : 0),
                   generation() & 0xFFFFFFFFu};
    std::optional<cost::PlanC> plan;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plans.find(key);
        if (it == g_plans.end()) {
            cost::Planner pl(w, epi, room);
            prim::cost2d::SparseShape ss;
            ss.items = sp.T;
            ss.nnz = k_ids ? sp.T : nnz.value_or(0);
            ss.mask_pages = sp.pages;
            ss.page_bytes = sp.page_bytes;
            ss.zero_fill = sp.zero_fill;
            if (g_plans.size() > 4096) {
                g_plans.clear();
            }
            it = g_plans.emplace(key, pl.plan_sparse(M, ss, in_l1, out_l1)).first;
        }
        plan = it->second;
    }
    if (!plan || plan->chunks.empty()) {
        refuse("no configuration fits (L1 room for the CBs)");
    }
    const auto& c = plan->chunks.front();
    prim::Automatmul2DChunk ch;
    ch.Mt = Mt;
    ch.Nt = w.Nt;
    ch.ibw = c.cfg.ibw;
    ch.sub_h = c.cfg.sh;
    ch.sub_w = c.cfg.sw;
    ch.pcm = Mt;
    ch.pcn = c.cfg.pcn;
    ch.l1acc = c.cfg.l1acc;
    ch.cb_budget = c.cfg.budget;
    ch.in0_amm = true;
    ch.bq = c.cfg.bq;
    ch.bg = c.cfg.bg;
    ch.sparse = sp;
    prim::NativeLaunch L;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = idt;
    L.cb_room = room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.config = ch;
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(
                           tt::tt_metal::TensorSpec(
                               oshape, tt::tt_metal::TensorLayout(
                                           data_type_of(odt),
                                           tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, tt::tt_metal::Tile({32, 32})),
                                           omc)),
                           dev);
    return ttnn::prim::automatmul_native_launch(a, b, out, L, std::nullopt, std::nullopt, std::nullopt, *side);
}

}  // namespace ttnn::experimental::automatmul
