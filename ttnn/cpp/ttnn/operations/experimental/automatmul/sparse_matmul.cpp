// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NWT R1 / SPM (DESIGN.md §2.43 R1): sparse_matmul (MoE experts) with ttnn.sparse_matmul's semantics, planned by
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
#include "device/amm_lock_scheme.hpp"
#include "device/automatmul_device_operation.hpp"
#include "device/model/call_path.hpp"
#include "device/model/planner.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn::experimental::automatmul {

namespace io_detail {  // matmul_io.cpp (NAT-4): the weight layout seen from a sub-device's worker rectangle
std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout> sub_view(
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& base,
    const tt::tt_metal::CoreRangeSet& cores);
}  // namespace io_detail

// (a named namespace: the op builds as a unity build, where anonymous namespaces' helpers collide)
namespace sp_detail {

namespace prim = ttnn::experimental::prim::automatmul;
namespace cost = prim::cost;

[[noreturn]] void sp_refuse(const std::string& why) { throw std::invalid_argument("automatmul sparse_matmul: " + why); }

uint64_t sp_vol(const ttnn::Shape& s, int from, int to) {  // product of dims [from, to) (negative: from the end)
    const int r = int(s.rank());
    from = from < 0 ? r + from : from;
    to = to < 0 ? r + to : to;
    uint64_t v = 1;
    for (int i = std::max(0, from); i < std::min(r, to); ++i) {
        v *= s[i];
    }
    return v;
}

bool sp_tile32(const Tensor& t) {
    return t.layout() == tt::tt_metal::Layout::TILE && t.tensor_spec().tile().get_height() == 32 &&
           t.tensor_spec().tile().get_width() == 32;
}

// SPM2: a TILE tensor in th x 32 tiles, th one of tt-metal's tile heights (1, 2, 4, 8, 16, 32), not transposed: its th
// (0: anything else)
uint32_t sp_tile_h(const Tensor& t) {
    if (t.layout() != tt::tt_metal::Layout::TILE) {
        return 0;
    }
    const auto& tl = t.tensor_spec().tile();
    const uint32_t h = tl.get_height();
    if (tl.get_width() != 32 || tl.get_transpose_within_face() || tl.get_transpose_of_faces() ||
        !(h == 1 || h == 2 || h == 4 || h == 8 || h == 16 || h == 32)) {
        return 0;
    }
    return h;
}

// SPM2: the share of an output's pages on its busiest DRAM bank: 1 / banks for an interleaved output; a DRAM-sharded
// one (every slot is written each call, zeros included, so the load follows the layout, not the mask): the busiest
// bank's shards (round robin over the shard grid's banks) over the tensor's pages (SPM7-T16: th x tw pages, tw 16 with
// experts in 32x16 tiles)
double sp_out_bank_share(const tt::tt_metal::MemoryConfig& mc, const ttnn::Shape& padded, uint32_t th, uint32_t banks,
                         uint32_t tw) {
    const double even = 1.0 / double(std::max<uint32_t>(banks, 1));
    if (mc.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
        mc.buffer_type() != tt::tt_metal::BufferType::DRAM) {
        return even;
    }
    const uint32_t r = padded.rank();
    const double rows = double(sp_vol(padded, 0, -1)) / th, cols = double(padded[-1]) / tw;  // pages: rows x cols
    uint64_t nshards = 1, spp = 1, nb = 1;
    if (mc.nd_shard_spec().has_value()) {
        const auto& nd = *mc.nd_shard_spec();
        const auto& ss = nd.shard_shape;
        const uint32_t sr = ss.rank();
        for (uint32_t i = 0; i < r; ++i) {
            const uint32_t sd = i + sr >= r ? ss[int(i + sr) - int(r)] : 1u;
            nshards *= (padded[i] + sd - 1) / std::max<uint32_t>(sd, 1);
        }
        spp = (uint64_t(sp_vol(ss, 0, -1)) + th - 1) / th * ((uint64_t(ss[-1]) + tw - 1) / tw);
        nb = nd.grid.num_cores();
    } else if (mc.shard_spec().has_value()) {
        const auto& sh = *mc.shard_spec();
        const uint64_t H = sp_vol(padded, 0, -1), Wd = padded[-1];
        nshards = ((H + sh.shape[0] - 1) / sh.shape[0]) * ((Wd + sh.shape[1] - 1) / sh.shape[1]);
        spp = ((sh.shape[0] + th - 1) / th) * ((sh.shape[1] + tw - 1) / tw);
        nb = sh.grid.num_cores();
    } else {
        return 1.0;  // (no spec: priced as if every page were on one bank)
    }
    nb = std::max<uint64_t>(1, std::min<uint64_t>(nb, banks));
    const double busiest = double((nshards + nb - 1) / nb) * double(spp);
    return std::min(1.0, std::max(even, busiest / std::max(1.0, rows * cols)));
}

// tt-metal's compute_sparse_matmul_output_shape (sparse_matmul_device_operation.cpp): B's batch dims inner, A's outer;
// none of A's when A is sparse together with B, none of B's when only A is; indexed: B's group axis is k long
ttnn::Shape sp_expanded_shape(const ttnn::Shape& sa, const ttnn::Shape& sb, bool as, bool bs, std::optional<uint32_t> k) {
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
using SpKey = std::tuple<uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t, bool,
                        bool, uint8_t, uint8_t, uint64_t, uint32_t, bool, bool, uint32_t, bool, uint32_t, uint32_t>;
std::mutex sp_mu;
std::map<SpKey, std::optional<cost::PlanC>> sp_plans;
// SPM7: the plan each weight's last sparse_matmul ran (last_info: users debugging a model, device sweeps), by content
std::map<uint64_t, SparseLastInfo> sp_last;

}  // namespace sp_detail

Tensor sparse_matmul(
    const Tensor& a,
    const Tensor& b,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_in,
    const std::optional<Tensor>& sparsity,
    const std::optional<Tensor>& indices,
    std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::string& kernel_dir,
    bool arg_tables,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    const std::optional<Tensor>& bias) {
    using namespace sp_detail;
    std::shared_ptr<const prim::WeightLayout> layout = layout_in;
    if (sub_device_id.has_value()) {  // planned and run on the sub-device's worker rectangle (as matmul, NAT-4)
        layout = io_detail::sub_view(
            layout_in, a.device()->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id));
    }
    const prim::WeightLayout& w = *layout;
    if (!is_input_a_sparse && !is_input_b_sparse) {
        sp_refuse("needs is_input_a_sparse or is_input_b_sparse (as ttnn.sparse_matmul)");
    }
    if (!sparsity.has_value()) {
        sp_refuse("needs sparsity (as ttnn.sparse_matmul; with indices it is checked, not read)");
    }
    // the activation: TILE th x 32 (th 1 .. 32, as tt-metal's tiles; SPM2: the tiny tiles read as they are, the output
    // in th x 32 tiles as tt-metal's), any float dtype, interleaved or sharded (read through its TensorAccessor)
    const uint32_t th = sp_tile_h(a);
    if (th == 0) {
        sp_refuse("a must be TILE with th x 32 tiles, th one of 1, 2, 4, 8, 16, 32 (as ttnn.sparse_matmul's tiles)");
    }
    const prim::Dt idt = dt_of(a.dtype());
    // the expert weights: [..., E, K, N], E its only batch dimension (the layout's batch)
    const auto& sa = a.logical_shape();
    const auto& sb = b.logical_shape();
    if (sb.rank() < 3 || sp_vol(sb, 0, -2) != sb[-3] || w.batch != sb[-3]) {
        sp_refuse("b must be [..., E, K, N] with E its only batch dimension, read in place as a batched weight");
    }
    // SPM2: 32x32 tiles, natural or stored transposed (transpose_tile, the unpacker transposes them back: matmul_block,
    // as tt-metal's IN1_TRANSPOSE_TILE), DRAM interleaved / height-sharded by expert, or L1 interleaved or sharded in any
    // layout (read tile by tile through its TensorAccessor, as tt-metal's in1 reader)
    if (w.trb || w.pairs || !w.il) {
        sp_refuse("b must be a [1, E, K, N] TILE weight in 32x32 tiles (natural or transposed) or 32x16 tiles, in DRAM "
               "(interleaved or height-sharded by expert) or L1");
    }
    // SPM7-T16 (DESIGN.md §2.79): experts in 32x16 tiles (ttnn.Tile((32, 16)), as ttnn.sparse_matmul takes them): Nt
    // counts 32x16 pages, the output is in [32, 16] tiles (tt-metal's {in0 tile height, in1 tile width}). With them the
    // activation must be in 32x32 tiles: an output tile [th, 16] below 32 rows is not taken (NAT8's 1D / 2D refuse it
    // too; no retile of tiny tiles: tt-metal defects T-2 / T-3)
    const uint32_t tw = w.tw;
    if (tw != 32 && (tw != 16 || th != 32)) {
        sp_refuse("experts in 32x16 tiles take an activation in 32x32 tiles (an output tile [" + std::to_string(th) +
               ", 16] is not supported)");
    }
    const uint32_t E = sb[-3];
    if (sa.rank() < 2 || (sa[-1] + 31) / 32 != w.Kt) {
        sp_refuse("a's K (" + std::to_string(sa[-1]) + ") does not match b's (" + std::to_string(w.K) + ")");
    }
    const uint32_t M = sa[-2];
    // (SPM4, F18: the per-group bias with input tiles below 32 rows is native: the bias pass adds row 0 of the 32-row
    // bias tile onto the th-row partials, build_sparse_program's scratch CB 9 in th x 32 fp32 tiles)
    const uint64_t Ab = sp_vol(sa, 0, -2);
    // tt-metal's batch_length: b-sparse A's batches x E, a-sparse A's batches, both E
    const uint64_t blen = (is_input_a_sparse && is_input_b_sparse) ? E : (is_input_a_sparse ? Ab : Ab * E);
    const Tensor& m = *sparsity;
    if (m.layout() != tt::tt_metal::Layout::ROW_MAJOR ||
        (m.dtype() != tt::tt_metal::DataType::BFLOAT16 && m.dtype() != tt::tt_metal::DataType::UINT16)) {
        sp_refuse("sparsity must be ROW_MAJOR bfloat16 (as ttnn.sparse_matmul reads it: 16-bit entries)");
    }
    if (m.logical_volume() != blen) {
        sp_refuse("sparsity has " + std::to_string(m.logical_volume()) + " entries, ttnn.sparse_matmul's batch length is " +
               std::to_string(blen));
    }
    if (nnz.has_value() && (*nnz == 0 || *nnz > blen)) {
        sp_refuse("nnz " + std::to_string(*nnz) + " must be in [1, " + std::to_string(blen) + "]");
    }
    prim::AutomatmulSparse sp;
    sp.E = E;
    sp.a_sparse = is_input_a_sparse;
    std::optional<uint32_t> k_ids;
    const Tensor* side = &m;
    if (indices.has_value()) {
        // indexed: one ROW_MAJOR UINT16 stick of k expert ids (tt-metal: b sparse; nnz must not be given)
        const Tensor& ix = *indices;
        if (!is_input_b_sparse) {
            sp_refuse("indices need is_input_b_sparse=True (as ttnn.sparse_matmul)");
        }
        if (nnz.has_value()) {
            sp_refuse("nnz must not be given with indices (as ttnn.sparse_matmul)");
        }
        if (ix.layout() != tt::tt_metal::Layout::ROW_MAJOR || ix.dtype() != tt::tt_metal::DataType::UINT16 ||
            ix.logical_shape()[-1] != ix.logical_volume()) {
            sp_refuse("indices must be one ROW_MAJOR UINT16 stick (as ttnn.sparse_matmul)");
        }
        const uint32_t k = ix.logical_volume();
        if (k == 0 || k > E) {
            sp_refuse("indices length " + std::to_string(k) + " must be in [1, E = " + std::to_string(E) + "]");
        }
        if (is_input_a_sparse) {  // tt-metal: one A batch per slot (A batch j for slot j)
            if (Ab < k) {
                sp_refuse("with indices and is_input_a_sparse, a must hold a batch per index (" + std::to_string(k) + ")");
            }
            sp.T = k;
            sp.D0 = 1;
        } else {  // every outer A batch takes the k slots
            if (Ab * k >= 65536) {
                sp_refuse("more than 65535 items");
            }
            sp.T = uint32_t(Ab * k);
            sp.D0 = k;
        }
        sp.k = k;
        sp.pages = 1;
        sp.page_bytes = k * 2;
        k_ids = k;
        side = &ix;
    } else {
        if (m.logical_shape()[-1] != E) {
            sp_refuse("sparsity must hold one row of E = " + std::to_string(E) +
                   " entries per outer batch (as ttnn.sparse_matmul)");
        }
        if (is_input_a_sparse && is_input_b_sparse && Ab < E) {
            sp_refuse("is_input_a_sparse and is_input_b_sparse: a must hold a batch per expert (E = " + std::to_string(E) +
                   ")");
        }
        if (blen >= 65536) {
            sp_refuse("more than 65535 items");
        }
        sp.T = uint32_t(blen);
        sp.D0 = is_input_a_sparse ? 1 : E;
        sp.pages = uint32_t(blen / E);
        sp.page_bytes = E * 2;
    }
    // the output: expanded (the inactive slots zero), indexed (k slots), or a caller's compact [1, nnz, M, N]
    const auto exp_shape = sp_expanded_shape(sa, sb, is_input_a_sparse, is_input_b_sparse, k_ids);
    const ttnn::Shape compact{1u, nnz.value_or(0), M, sb[-1]};
    prim::Dt odt = dtype.has_value() ? dt_of(*dtype) : idt;
    tt::tt_metal::MemoryConfig omc = memory_config.value_or(tt::tt_metal::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    if (output.has_value()) {
        if (dtype.has_value() && output->dtype() != *dtype) {
            sp_refuse("the output tensor's dtype differs from dtype (as ttnn.sparse_matmul)");
        }
        odt = dt_of(output->dtype());
        omc = output->memory_config();
        const auto& so = output->logical_shape();
        if (so == compact && nnz.has_value() && !k_ids && so != exp_shape) {
            sp.cap = *nnz;
        } else if (so != exp_shape) {
            sp_refuse("the output tensor's shape must be the expanded / indexed shape or [1, nnz, M, N] with nnz");
        }
        const auto& otl = output->tensor_spec().tile();
        if (tw == 32 ? sp_tile_h(*output) != th
                     : (output->layout() != tt::tt_metal::Layout::TILE || otl.get_height() != th ||
                        otl.get_width() != tw || otl.get_transpose_within_face() || otl.get_transpose_of_faces())) {
            sp_refuse("the output tensor's tiles must be " + std::to_string(th) + " x " + std::to_string(tw) +
                   " (the input's tile height x the experts' tile width, as ttnn.sparse_matmul)");
        }
    }
    const bool out_l1 = omc.buffer_type() == tt::tt_metal::BufferType::L1;
    // (SPM7-T16, DESIGN §2.79: bf8 / bf4 outputs with experts in 32x16 tiles are served: the sparse program's output CB
    // steps by the 64 B-aligned page (576 / 320 B) and its writer moves whole pages (AMM_OUT_TB), so its posted-write
    // fence reads a 64 B-aligned window, not NAT8-2's 32 B-off one; device-checked, Galaxy 294605 / QB2)
    sp.zero_fill = !k_ids && sp.cap == 0;
    // the indexed mode's per-group bias (tt-metal: indices only; TILE bf16 interleaved, padded [E, 32, N], tile row e =
    // group e's bias, added row-broadcast inside the matmul): the in1 reader-writer reads tile row ids[j] per item, the
    // compute adds it in the last K block (mm2d_compute AMM_BIAS, popped per phase)
    if (bias.has_value()) {
        const Tensor& bt = *bias;
        if (!k_ids) {
            sp_refuse("a bias needs indices (indexed mode, as ttnn.sparse_matmul)");
        }
        const auto& bp = bt.padded_shape();
        // (SPM7-T16: with experts in 32x16 tiles the bias in 32x16 tiles, as ttnn.sparse_matmul: its tile width the
        // in1 tile's)
        const auto& btl = bt.tensor_spec().tile();
        const bool btile = tw == 32 ? sp_tile32(bt)
                                    : (bt.layout() == tt::tt_metal::Layout::TILE && btl.get_height() == 32 &&
                                       btl.get_width() == tw && !btl.get_transpose_within_face());
        if (!btile || bt.dtype() != tt::tt_metal::DataType::BFLOAT16 ||
            bt.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED || bp.rank() < 3 ||
            bp[-1] != w.Nt * tw || bp[-2] != 32 || bp[-3] != E || bp.volume() != uint64_t(E) * 32 * w.Nt * tw) {
            sp_refuse("bias must be TILE bfloat16 interleaved in 32 x " + std::to_string(tw) +
                   " tiles with padded shape [E, 32, N] (as ttnn.sparse_matmul)");
        }
    }
    const bool in_l1 = a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    const ttnn::Shape oshape = sp.cap ? compact : exp_shape;
    const uint32_t Mt = (M + th - 1) / th;
    // the plan (cached per signature), under the fabric bit (FAB, DESIGN.md 2.41 item 4)
    cost::CostEpi epi;
    epi.odt = odt;
    epi.idt = idt;
    epi.bias = bias.has_value();
    epi.bdt = prim::Dt::BF16;
    auto* dev = a.device();
    const bool fab = fabric_enabled(dev);
    const prim::FabricScope fab_scope(fab);
    uint32_t out_pb = 0;
    if (!output.has_value() && out_l1) {  // an L1 output about to be allocated lowers every bank (as plan_entry)
        const uint32_t banks = dev->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
        const uint64_t tiles = sp_vol(oshape, 0, -2) * Mt * w.Nt;
        out_pb = uint32_t((tiles + banks - 1) / banks) * ((prim::hw::out_tile_bytes(th, odt, tw) + 63) / 64 * 64);
    }
    const auto room = cost::call_cb_room(cost::cb_room_from_allocator(dev, out_pb));
    const bool mask_l1 = side->memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    // SPM2: a DRAM-sharded output's busiest bank (its share of the output pages), priced instead of the even spread
    const ttnn::Shape opad{static_cast<uint32_t>(sp_vol(oshape, 0, -2)), Mt * th, w.Nt * tw};
    const double out_share = sp_out_bank_share(omc, output.has_value() ? output->padded_shape() : opad, th,
                                               dev->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM), tw);
    const uint32_t share_q = uint32_t(std::llround(out_share * 1e6));
    const SpKey key{w.content_hash(), Mt, sp.T, sp.E, sp.D0, sp.k, nnz.value_or(0), sp.zero_fill, sp.cap, in_l1,
                   out_l1, uint8_t(odt), uint8_t(idt), uint64_t(room.value_or(0)) + (room ? 1ULL << 40 : 0),
                   uint32_t(generation() & 0xFFFFFFFFu), fab, mask_l1, sp.pages, bias.has_value(), th, share_q};
    std::optional<cost::PlanC> plan;
    {
        std::lock_guard<std::mutex> lock(sp_mu);
        auto it = sp_plans.find(key);
        if (it == sp_plans.end()) {
            cost::Planner pl(w, epi, room);
            prim::cost2d::SparseShape ss;
            ss.items = sp.T;
            ss.nnz = k_ids ? sp.T : (sp.cap ? std::min(sp.cap, sp.T) : nnz.value_or(0));
            ss.mask_pages = sp.pages;
            ss.page_bytes = sp.page_bytes;
            ss.zero_fill = sp.zero_fill;
            ss.indexed = k_ids.has_value();
            ss.mask_l1 = mask_l1;
            ss.in0_rows = sp.D0 == 1 ? 0 : uint32_t(Ab);  // b-sparse / indexed b: the items of a row share its block
            ss.th = th;                                  // SPM2: the activation's (and output's) tile height
            ss.out_share = out_share;                    // SPM2: the output's busiest DRAM bank
            if (sp_plans.size() > 4096) {
                sp_plans.clear();
            }
            it = sp_plans.emplace(key, pl.plan_sparse(M, ss, in_l1, out_l1)).first;
        }
        plan = it->second;
    }
    if (!plan || plan->chunks.empty()) {
        sp_refuse("no configuration fits (L1 room for the CBs)");
    }
    const auto& c = plan->chunks.front();
    {
        std::lock_guard<std::mutex> lock(sp_mu);
        if (sp_last.size() > 4096) {
            sp_last.clear();
        }
        sp_last[w.content_hash()] = SparseLastInfo{plan->t_us, c.cfg.pcn, c.cfg.bg, c.cfg.ibw, c.cfg.sh, c.cfg.sw,
                                                   c.cfg.sp_s1, c.cfg.sp_vc, c.cfg.cores, c.cfg.sp_res, c.cfg.sp_mc};
    }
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
    sp.res = c.cfg.sp_res;
    sp.in1_slots = c.cfg.sp_s1;  // SPM2
    sp.mc = c.cfg.sp_mc;
    sp.vc = c.cfg.sp_vc;  // SPM4
    sp.frd = c.cfg.sp_frd;
    ch.sparse = sp;
    prim::NativeLaunch L;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = idt;
    L.epi.bias = bias.has_value();
    L.epi.bdt = prim::Dt::BF16;
    L.cb_room = room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fab;
    L.config = ch;
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(
                           tt::tt_metal::TensorSpec(
                               oshape, tt::tt_metal::TensorLayout(
                                           data_type_of(odt),
                                           tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, tt::tt_metal::Tile({th, tw})),
                                           omc)),
                           dev);
    return ttnn::prim::automatmul_native_launch(a, b, out, L, std::nullopt, std::nullopt, bias, *side);
}

std::optional<SparseLastInfo> sparse_last_info(const prim::WeightLayout& w) {
    std::lock_guard<std::mutex> lock(sp_detail::sp_mu);
    const auto it = sp_detail::sp_last.find(w.content_hash());
    if (it == sp_detail::sp_last.end()) {
        return std::nullopt;
    }
    return it->second;
}

}  // namespace ttnn::experimental::automatmul
