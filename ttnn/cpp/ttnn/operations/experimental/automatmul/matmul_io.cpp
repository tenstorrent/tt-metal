// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The public matmul entry's input / output adapter (IO, 2026-12-01; DESIGN.md §2.22, SUPPORT_MATRIX.md). Every input
// and output configuration a ttnn.matmul / ttnn.linear call can bring is either
//   native:    passed to matmul() as it is (the kernels read / write it in place), or
//   converted: one ttnn op turns it into what matmul() reads (before) or what the caller asked for (after), or
//   refused:   std::invalid_argument (Python ValueError) before anything runs.
// matmul() sees only native configurations. The conversions a call ran are recorded in last_info()["io"]. NAT
// (2026-12-04): bf8 / bf4 / fp32 activations and bf8 / bf4 outputs (32x32 tiles), L1 block COL_MAJOR and L1-sharded
// tensors at any M are native (no op here; DESIGN.md §2.24).

#include "native_matmul.hpp"
#include "automatmul.hpp"  // dt_of (SPM2: was reached through the unity build's batch only)

#include <cctype>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif

#include "device/amm_debug.hpp"
#include "device/amm_hw.hpp"
#include "device/amm_unary.hpp"
#include "device/l1s/l1s_geometry.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/to_layout/to_layout_op.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"

namespace ttnn::experimental::automatmul {

// (a named namespace: the op builds as a unity build, where an anonymous namespace's helpers collide with
// native_matmul.cpp's)
namespace io_detail {

namespace prim = ttnn::experimental::prim::automatmul;
using tt::tt_metal::BufferType;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;

[[noreturn]] void refuse(const std::string& m) { throw std::invalid_argument("automatmul: " + m); }

// NAT11 hotfix 2 (SUPPORT_MATRIX defect T-3): a 16x32-tile input the tiny-tile plans do not read is refused; it is never
// retiled to 32x32 (to_layout ROW_MAJOR then TILE returned wrong data: Galaxy 292916, bf16 M 1024 K 2048, PCC 0.015)
[[noreturn]] void refuse_retile16(uint32_t M) {
    refuse("a bfloat16 activation in 16x32 tiles at M = " + std::to_string(M) +
           " has no tiny-tile plan here (above 256 rows, a bias the plan cannot fuse, or no shape fits), and ttnn's "
           "retile of 16x32 tiles to 32x32 (to_layout) returns wrong data on Blackhole: pass 32x32 tiles, or "
           "fallback=True (ttnn.matmul)");
}

bool is_float(DataType d) {
    return d == DataType::BFLOAT16 || d == DataType::FLOAT32 || d == DataType::BFLOAT8_B || d == DataType::BFLOAT4_B;
}

const char* dt_name(DataType d) {
    switch (d) {
        case DataType::BFLOAT16: return "bfloat16";
        case DataType::FLOAT32: return "float32";
        case DataType::BFLOAT8_B: return "bfloat8_b";
        case DataType::BFLOAT4_B: return "bfloat4_b";
        default: return "an integer dtype";
    }
}

std::string mc_name(const MemoryConfig& mc) {
    std::string s = mc.buffer_type() == BufferType::L1 ? "L1" : "DRAM";
    switch (mc.memory_layout()) {
        case TensorMemoryLayout::INTERLEAVED: return s + " interleaved";
        case TensorMemoryLayout::WIDTH_SHARDED: return s + " width-sharded";
        case TensorMemoryLayout::HEIGHT_SHARDED: return s + " height-sharded";
        case TensorMemoryLayout::BLOCK_SHARDED: return s + " block-sharded";
        default: return s + " sharded";
    }
}

bool sharded(const MemoryConfig& mc) { return mc.memory_layout() != TensorMemoryLayout::INTERLEAVED; }

MemoryConfig interleaved(BufferType bt) { return bt == BufferType::L1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG; }

// the shard geometry the GATHER program reads / writes (l1s::shard_geom); false where it throws
bool shards_ok(const MemoryConfig& mc, uint32_t rows_t, uint32_t cols_t, uint32_t th) {
    try {
        (void)prim::l1s::shard_geom(mc, rows_t, cols_t, th);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// an L1 sharded output config matmul() writes as it is: an explicit spec its writers address, or WIDTH_SHARDED without
// a spec (tt-metal's DRAM-sharded matmul output layout, l1s::default_out_mc)
bool out_native(const MemoryConfig& mc, uint32_t Mt, uint32_t out_Nt, uint32_t th) {
    if (!sharded(mc)) {
        return true;
    }
    if (mc.buffer_type() != BufferType::L1) {
        return false;
    }
    if (!mc.shard_spec().has_value()) {  // (an ND shard spec alone: converted, the writers address 2D shard specs)
        return mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED && !mc.nd_shard_spec().has_value();
    }
    return shards_ok(mc, Mt, out_Nt, th);
}

// the activation string / key of matmul() -> the unary op ttnn::add applies after a bias (act(x W + b), as ttnn.linear).
// NAT6 (F7): parsed by hw::act_key (the kernels' own parser: strings and KEY:op:p0:p1:p2 alike), so every activation the
// kernels fuse has its post-add form (selu / softplus included: binary_ng runs them as post-activations through the
// unary op's SFPU kernels). Called before any device work: a refusal never follows a launched matmul.
operations::unary::EltwiseUnaryWithParam unary_of(const std::string& act) {
    using operations::unary::UnaryOpType;
    using U = operations::unary::EltwiseUnaryWithParam;
    auto bits = [](uint32_t u) {
        float f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    };
    const auto k = prim::hw::act_key(act);  // (throws std::invalid_argument for an unknown activation)
    const std::string& op = k->op;
    if (op == "UNARY") {  // NAT12: any ttnn unary op (its key: op | parameter count << 16, the parameters' fp32 bits)
        const auto t = static_cast<UnaryOpType>(prim::hw::unary_op_of(*k));
        const uint32_t np = prim::hw::unary_nparams_of(*k);
        if (np == 0) return U(t);
        if (np == 1) return U(t, bits(k->p1));
        return U(t, bits(k->p1), bits(k->p2));
    }
    if (op == "RELU") return U(UnaryOpType::RELU);
    if (op == "SILU") return U(UnaryOpType::SILU);
    if (op == "GELU") return U(UnaryOpType::GELU, static_cast<float>(k->p0));
    if (op == "GELU_TANH") return U(UnaryOpType::GELU_TANH);
    if (op == "TANH") return U(UnaryOpType::TANH, static_cast<float>(k->p0));
    if (op == "SIGMOID") return U(UnaryOpType::SIGMOID, static_cast<float>(k->p0), static_cast<float>(k->p1));
    if (op == "RELU6") return U(UnaryOpType::RELU6);
    if (op == "HARDSIGMOID") return U(UnaryOpType::HARDSIGMOID);
    if (op == "HARDTANH") return U(UnaryOpType::HARDTANH, bits(k->p0), bits(k->p1));
    if (op == "SELU") return U(UnaryOpType::SELU, bits(k->p0), bits(k->p1));          // NAT6: (scale, alpha)
    if (op == "SOFTPLUS") return U(UnaryOpType::SOFTPLUS, bits(k->p0), bits(k->p1));  // NAT6: (beta, threshold)
    refuse("activation " + act + " cannot follow a bias");
}

// NAT-4 sub_device_id: the weight layout as seen from a sub-device's worker rectangle [x0, x1] x [y0, y1]: grid gx / gy
// the rectangle's size, co the rectangle's NoC coordinates (local (x, y) -> die (x + x0, y + y0)), ox / oy the origin
// (the program factory translates the programs' cores by it), subdev (1D / 2D plans only). Cached per (weight layout,
// rectangle) so a call signature is planned once; an entry whose weight layout is gone is rebuilt.
std::shared_ptr<const prim::WeightLayout> sub_view(const std::shared_ptr<const prim::WeightLayout>& base,
                                                   const tt::tt_metal::CoreRangeSet& cores) {
    const auto bb = cores.bounding_box();
    if (cores.num_cores() != bb.size()) {
        refuse("sub_device_id: the sub-device's worker cores must form one rectangle (as tt-metal's 1D / 2D programs "
               "need)");
    }
    const uint32_t x0 = bb.start_coord.x, y0 = bb.start_coord.y, x1 = bb.end_coord.x, y1 = bb.end_coord.y;
    if (base->subdev || x1 >= base->gx || y1 >= base->gy) {
        refuse("sub_device_id: the sub-device's rectangle is outside the weight's die grid");
    }
    using K = std::tuple<const prim::WeightLayout*, uint32_t, uint32_t, uint32_t, uint32_t>;
    static std::mutex mu;
    static std::map<K, std::pair<std::weak_ptr<const prim::WeightLayout>, std::shared_ptr<const prim::WeightLayout>>>
        views;
    std::lock_guard<std::mutex> lock(mu);
    const K key{base.get(), x0, y0, x1, y1};
    auto it = views.find(key);
    if (it != views.end() && !it->second.first.expired() && it->second.first.lock() == base) {
        return it->second.second;
    }
    auto v = std::make_shared<prim::WeightLayout>(*base);
    v->call_cache.reset();  // (its own planned signatures)
    v->cached_hash_ = 0;
    v->gx = x1 - x0 + 1;
    v->gy = y1 - y0 + 1;
    v->ox = x0;
    v->oy = y0;
    v->subdev = true;
    v->co.clear();
    for (uint32_t y = 0; y < v->gy; ++y) {
        for (uint32_t x = 0; x < v->gx; ++x) {
            v->co[{x, y}] = base->co.at({x + x0, y + y0});
        }
    }
    if (base->phys_x.size() >= size_t(x1 + 1)) {  // HRV2: the rectangle's columns of the column model
        v->phys_x.assign(base->phys_x.begin() + x0, base->phys_x.begin() + x1 + 1);
    }
    v->die_phys_x.clear();  // HRV2: and of every die (the broadcast guard's)
    for (const auto& px : base->die_phys_x) {
        if (px.size() >= size_t(x1 + 1)) {
            v->die_phys_x.emplace_back(px.begin() + x0, px.begin() + x1 + 1);
        }
    }
    v->readers.clear();  // (bank anchors: BANDS / ROWS only, not planned on a sub-device)
    for (const auto& r : base->readers) {
        if (r[0] >= x0 && r[0] <= x1 && r[1] >= y0 && r[1] <= y1) {
            v->readers.push_back({r[0] - x0, r[1] - y0, r[2], r[3]});
        }
    }
    std::shared_ptr<const prim::WeightLayout> cv = v;
    views[key] = {base, cv};
    return cv;
}

// a view with a new logical / padded shape on the same buffer (tile layout: no data moves)
Tensor view_as(const Tensor& t, const ttnn::Shape& logical, const ttnn::Shape& padded) {
    return ttnn::experimental::view(t, logical, padded);
}

Tensor io_impl(
    const Tensor& a_in,
    const Tensor& w,
    const std::shared_ptr<const prim::WeightLayout>& layout,
    const std::optional<std::string>& activation,
    const std::optional<DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables,
    std::vector<std::string> io,  // the conversions this call ran (last_info()["io"])
    bool allow_tiny,
    std::optional<uint32_t> coff = std::nullopt,  // NAT5: in0_column_offset (read in place)
    bool untilize_out = false,                    // NAT12b: program_config.untilize_out (a row-major output)
    const std::optional<Tern>& tern = std::nullopt,  // GCL5 (C9): the fused addcmul
    const std::optional<Tensor>& a2_in = std::nullopt) {  // GCL4: the K suffix of a two-tensor input (a_in the prefix)
    std::vector<Tensor> temps;    // converted copies, freed after the call
    auto keep = [&](const Tensor& t) {
        if (t.buffer() != a_in.buffer()) {  // (an op that returned its input as it was owns nothing new)
            temps.push_back(t);
        }
        return t;
    };
    if (!a_in.is_allocated() || a_in.storage_type() != StorageType::DEVICE) {
        refuse("the input must be a tensor allocated on the device");
    }
    // USE2 (DESIGN.md 2.51): operands on another device are user input (the device operation's TT_FATAL before)
    if (w.storage_type() == StorageType::DEVICE && a_in.device() != w.device()) {
        refuse("the input and the weight are on different devices");
    }
    if (output.has_value() && (!output->is_allocated() || output->storage_type() != StorageType::DEVICE ||
                               output->device() != a_in.device())) {
        refuse("output_tensor must be allocated on the input's device");
    }
    if (bias.has_value() && (!bias->is_allocated() || bias->storage_type() != StorageType::DEVICE ||
                             bias->device() != a_in.device())) {
        refuse("bias must be a tensor allocated on the input's device");
    }
    if (a_in.logical_shape().rank() < 2) {
        refuse("input must be [..., M, K] (rank >= 2), got rank " + std::to_string(a_in.logical_shape().rank()));
    }
    // GCL5 (C9): tt-metal's fused addcmul: no activation with it (as tt-metal's ops), its operands on the device
    if (tern.has_value()) {
        if (activation.has_value()) {
            refuse("a fused activation together with the addcmul ternary is not supported (as tt-metal)");
        }
        for (const Tensor* t : {&tern->a, &tern->b}) {
            if (!t->is_allocated() || t->storage_type() != StorageType::DEVICE || t->device() != a_in.device()) {
                refuse("addcmul_input_tensor1 / 2 must be tensors allocated on the input's device");
            }
        }
    }
    if (!is_float(a_in.dtype())) {
        refuse(std::string("input dtype must be bfloat16, bfloat8_b, bfloat4_b or float32, got ") + dt_name(a_in.dtype()));
    }
    const bool pair = activation.has_value() && prim::hw::is_pair(prim::hw::act_key(activation));
    // GCL4 F22: a row bias of the paired width [g0, u0, g1, u1, ...] (tt-metal's fuse_swiglu order) fused by the 2D
    // program before the gate / up fold, on a paired weight read in place in natural order (wrap_ag_weight swiglu: the
    // bias's columns are the weight's; a prepared paired weight's strip order has no user-visible bias order). Debug
    // hook SWIGLU_BIAS=0: refused (A / B). (The NaN at N' 4352 was the pairs read as permuted strips: e1510366536.)
    const bool f22 = bias.has_value() && pair && layout->pairs && layout->il && !layout->trb &&
                     prim::debug::get_or("SWIGLU_BIAS", "") != "0";
    if (bias.has_value() && pair && !f22) {
        refuse("a bias with activation='swiglu' is served on tt-metal's fuse_swiglu weight read in place by the "
               "collectives (all_gather_matmul swiglu=True) only (the bias precedes the pair's fold)");
    }
    // NAT6 (F7): the activation a bias added after the call carries (act(x W + b)), resolved before any device work, so
    // a call is refused before its matmul runs, never after (it leaked the result before)
    std::vector<operations::unary::EltwiseUnaryWithParam> post_acts;
    if (bias.has_value() && activation.has_value() && !pair) {  // (GCL4 F22: SwiGLU's bias is fused before the fold)
        post_acts.push_back(unary_of(*activation));
    }
    // GCL4 (two-tensor input; tt-metal's minimal_matmul_strided_reduce_scatter_async with x = [prefix, suffix]
    // concatenated over K): read in place by the 2D program's own in0 sender, K block by K block from one tensor or the
    // other (no concat). TILE 32x32 in one float dtype (tt-metal refuses a mismatch too), any placement each
    // (interleaved or sharded, L1 or DRAM: two interleaved tensors in one buffer type are walked by bank, else both are
    // read through their TensorAccessors), the same leading dims and rows; refused with anything this would have to
    // convert first (row-major; 16x32 / 8x32 tiles: tt-metal accepts those and returns wrong data, defect T-10; a
    // sharded part with leading dims to fold), transpose_a, in0_column_offset, the fused addcmul, a batched / sparse
    // weight, SwiGLU's paired read
    if (a2_in.has_value()) {
        const Tensor& b = *a2_in;
        if (!b.is_allocated() || b.storage_type() != StorageType::DEVICE || b.device() != a_in.device()) {
            refuse("the second input tensor (concatenated over K) must be allocated on the input's device");
        }
        const auto& s1 = a_in.logical_shape();
        const auto& s2 = b.logical_shape();
        bool same = s1.rank() == s2.rank() && s1.rank() >= 2;
        for (size_t i = 0; same && i + 1 < s1.rank(); ++i) {
            same = s1[i] == s2[i];
        }
        auto t32 = [](const Tensor& t) {
            return t.layout() == Layout::TILE && t.tensor_spec().tile().get_height() == 32 &&
                   t.tensor_spec().tile().get_width() == 32;
        };
        if (!same || !t32(a_in) || !t32(b) || a_in.dtype() != b.dtype() || !is_float(a_in.dtype())) {
            refuse("a two-tensor input (concatenated over K) is read in place as two TILE tensors in 32x32 tiles (16x32 "
                   "/ 8x32 tiles are refused: tt-metal returns wrong data for them, defect T-10) in one float dtype, "
                   "with the same leading dims and M");
        }
        uint64_t lead = 1;
        for (size_t i = 0; i + 2 < s1.rank(); ++i) {
            lead *= s1[i];
        }
        if (lead > 1 && (sharded(a_in.memory_config()) || sharded(b.memory_config()))) {
            refuse("a two-tensor input with a sharded part takes leading dims of 1 (its rows are not folded)");
        }
        if (s1[-1] == 0 || s2[-1] == 0) {
            refuse("a two-tensor input's tensors must both hold K columns");
        }
        if (transpose_a || coff.has_value() || tern.has_value() || layout->batch > 1 ||
            (activation.has_value() && prim::hw::is_pair(prim::hw::act_key(activation)))) {
            refuse("a two-tensor input is not served with transpose_a, in0_column_offset, the fused addcmul, a batched "
                   "or sparse weight, or SwiGLU");
        }
        // (as tt-metal's fused concat: each tensor on its own padded tiles, prefix_padded_K + suffix_padded_K = the
        // weight's K, the weight padded per segment, prepare_weight_for_concatenated_input; a prefix K that is not a
        // multiple of 32 reads its zero-padded last tile against the weight's zero rows)
        if ((s1[-1] + 31) / 32 * 32 + (s2[-1] + 31) / 32 * 32 != layout->K) {
            refuse("a two-tensor input's padded K = " + std::to_string((s1[-1] + 31) / 32 * 32) + " + " +
                   std::to_string((s2[-1] + 31) / 32 * 32) + " does not match weight K = " + std::to_string(layout->K) +
                   " (each tensor on its own tiles, the weight padded per segment, as tt-metal's fused concat)");
        }
    }
    if (coff.has_value() && (transpose_a || sharded(a_in.memory_config()) || a_in.layout() != Layout::TILE)) {
        // NAT5: as tt-metal's validate_matmul_in0_column_window (an interleaved TILE input, no transpose_a)
        refuse("in0_column_offset needs an interleaved TILE input and no transpose_a (as ttnn.linear)");
    }
    // ---- output dtype: as ttnn.matmul, the input's dtype when none is given
    const DataType out_dt = dtype.value_or(output.has_value() ? output->dtype() : a_in.dtype());
    if (!is_float(out_dt)) {
        refuse(std::string("output dtype must be bfloat16, float32, bfloat8_b or bfloat4_b, got ") + dt_name(out_dt));
    }
    // NAT8 (DESIGN §2.73): a weight in 32x16 tiles is served natively (the 1D / 2D programs; output in [32, 16] tiles, as
    // tt-metal) on an interleaved 32x32-tile input and an interleaved output written as it is; no conversion route
    // around it (ttnn's untilize of 32x16 tiles is wrong on Blackhole, NAT round 3)
    if (layout->tw != 32) {
        const auto t = a_in.tensor_spec().tile();
        // NAT15 (DESIGN.md 2.75): transpose_a (the in0 transpose pass's packer MOP, AMM_TR_TDIM) and bfloat8_b /
        // bfloat4_b outputs in [32, 16] tiles (the fence's 64 B-aligned reads, AMM_OW_A64) are served (refused in 2.73)
        const MemoryConfig wmc =
            output.has_value() ? output->memory_config() : memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
        if (bias.has_value()) {
            // a [1, N] row bias in the output's [32, 16] tiles is fused by the 1D / 2D programs (its pages line up with
            // the output's columns, as tt-metal's FUSE_BIAS reads them); any other bias would need an add after, which
            // ttnn's eltwise add refuses for 32x16 tiles (binary_ng's 32x32-tile check)
            const auto bt = bias->tensor_spec().tile();
            const auto& bs = bias->logical_shape();
            uint64_t blead = 1;
            for (size_t i = 0; i + 1 < bs.rank(); ++i) {
                blead *= bs[i];
            }
            // (bf16 / fp32: 1024 / 2048 B pages, DRAM-aligned in the bias CB; a block-float 32x16 page is 544 / 288 B)
            if (bias->layout() != Layout::TILE || bt.get_height() != 32 || bt.get_width() != layout->tw || blead != 1 ||
                bs[-1] != layout->N || (bias->dtype() != DataType::BFLOAT16 && bias->dtype() != DataType::FLOAT32) ||
                pair) {
                refuse("with a weight in 32x16 tiles a bias is fused as a [1, N] bf16 / fp32 row in 32x16 tiles; this "
                       "bias would be added after the call, which ttnn's eltwise add refuses for 32x16 tiles "
                       "(DESIGN 2.73)");
            }
        }
        if (a_in.layout() != Layout::TILE || t.get_height() != 32 || t.get_width() != 32 ||
            sharded(a_in.memory_config()) || sharded(wmc)) {
            refuse("a weight in 32x16 tiles takes an interleaved TILE input in 32x32 tiles and an interleaved output "
                   "(DESIGN 2.73)");
        }
        if (output.has_value()) {
            const auto ot = output->tensor_spec().tile();
            if (output->layout() != Layout::TILE || ot.get_height() != 32 || ot.get_width() != layout->tw ||
                output->dtype() != out_dt) {
                refuse("output_tensor with a weight in 32x16 tiles must be in TILE layout with [32, 16] tiles, in the "
                       "output dtype (written in place, as tt-metal)");
            }
        }
    }

    // ---- input: layout, tile, dtype, transpose, placement, leading dims
    Tensor a = a_in;
    if (a.layout() == Layout::ROW_MAJOR) {
        if (sharded(a.memory_config())) {
            a = keep(ttnn::to_memory_config(a, interleaved(a.memory_config().buffer_type())));
            io.push_back("in0: " + mc_name(a_in.memory_config()) + " row-major -> interleaved (to_memory_config)");
        }
        a = keep(ttnn::to_layout(a, Layout::TILE));
        io.push_back("in0: row-major -> 32x32 tiles (to_layout)");
    }
    {
        const auto t = a.tensor_spec().tile();
        const uint32_t th = t.get_height(), tw = t.get_width();
        const uint32_t M = a.logical_shape()[-2];
        bool lead1 = true;
        for (size_t i = 0; i + 2 < a.logical_shape().rank(); ++i) {
            lead1 = lead1 && a.logical_shape()[i] == 1;
        }
        // tiny tiles are read by one BANDS band, batches folded: 16-row tiles up to 256 rows (NAT-4), 8-row tiles up to
        // 128 rows (TINY, DESIGN.md 2.71); other tiles go through row-major
        uint32_t rows_t = 0;
        if (th == 16 || th == 8) {
            uint32_t Bl = 1;
            for (size_t i = 0; i + 2 < a.logical_shape().rank(); ++i) {
                Bl *= a.logical_shape()[i];
            }
            rows_t = Bl * ((M + th - 1) / th * th);
        }
        const bool tile_ok = tw == 32 && (th == 32 || (!transpose_a && ((th == 8 && rows_t <= 128) ||
                                                                         (th == 16 && rows_t <= 256))));
        if (!tile_ok) {
            if (!(th == 16 && tw == 32)) {
                // the device retile goes through untilize, which returns wrong data for 8x32 and 32x16 tiles in this
                // tt-metal (main 21a3626, measured on BH 2026-12-01: to_layout(ROW_MAJOR) of an 8x32 / 32x16-tile
                // tensor differs from its contents; 16x32 is exact). Refused rather than computed wrong.
                refuse("input in " + std::to_string(th) + "x" + std::to_string(tw) + " tiles " +
                       (tw == 32 ? "at M = " + std::to_string(M) + (lead1 ? "" : " with batch dims") +
                                       " (8-row tiles are read natively up to 128 rows, batches folded)"
                                 : std::string("(tile width must be 32)")) +
                       "; ttnn cannot retile it on device correctly: pass 32x32 or 16x32 tiles");
            }
            // (NAT5 R3: ttnn's untilize of fp32 16x32 tiles is wrong on Blackhole from the second tile row on, so an fp32
            // retile is not correct either: refused with the other fp32 tiny tiles below, DESIGN 2.59)
            if (a.dtype() == DataType::FLOAT32) {
                refuse("a float32 activation in " + std::to_string(th) + "x32 tiles above 256 rows is not served yet "
                       "(open, DESIGN 2.59: ttnn's untilize of fp32 tiny tiles is wrong on Blackhole, so no retile is "
                       "correct); pass 32x32 tiles, or fallback=True (ttnn.matmul)");
            }
            if (a.dtype() != DataType::BFLOAT16) {
                // (NAT round 3: ttnn::typecast of block-float tiny tiles returns wrong data on Blackhole)
                refuse(std::string("a ") + dt_name(a.dtype()) + " activation in " + std::to_string(th) +
                       "x32 tiles is read natively only by the decode plans (M <= 32, one batch); its retile through "
                       "typecast returns wrong data on Blackhole: pass 32x32 tiles");
            }
            // NAT11 hotfix 2 (2026-12-18, SUPPORT_MATRIX defect T-3): the retile to 32x32 (to_layout ROW_MAJOR, then
            // TILE) returned wrong data for bf16 16x32 tiles (Galaxy 292916 / QB2 292896: M 1024 K 2048, PCC 0.015,
            // every row), so no 16x32 retile runs: refused before any device work
            refuse_retile16(M);
        }
    }
    // bf16 / fp32 / bf8 / bf4 activations are unpacked by the kernels as given (NAT, IO-3) in 32x32 tiles; the
    // tiny-tile decode plans read bf16 only
    if ((a.dtype() == DataType::BFLOAT8_B || a.dtype() == DataType::BFLOAT4_B) && a.tensor_spec().tile().get_height() == 8) {
        // tt-metal refuses block-float activations in 8x32 tiles (matmul_device_operation.cpp:213), and ttnn::typecast
        // of them returns wrong data on Blackhole (NAT round 3), so they stay refused
        refuse(std::string("a ") + dt_name(a.dtype()) +
               " activation in 8x32 tiles is not supported (tt-metal refuses it too); pass 16x32 / 32x32 tiles or bfloat16");
    }
    // NAT-4 (NAT-5): block-float activations in 16x32 tiles are read as they are by the tiny-tile BANDS plans (the
    // pages at the buffer's aligned page size).
    // NAT5 (DESIGN 2.59): fp32 tiny tiles are refused until the native read is right. The route before NAT5
    // (ttnn::typecast to bf16) is wrong on Blackhole: typecast of fp32 16x32 / 8x32 tiles corrupts every tile row but
    // the first (8x32: all of them); ttnn's untilize of fp32 16x32 tiles too (no retile is correct); and the tiny-tile
    // plans' native fp32 read was wrong on some plans (QB2 290011, 2048 x 2048: M 48 / 256 16x32, M 32 8x32).
    // tt-metal's matmul reads them correctly (Galaxy 290751), so this is an open item, not a tt-metal limit. Debug
    // hook FP32_TINY=native keeps the native read (diagnosis only).
    if (a.dtype() == DataType::FLOAT32 && a.tensor_spec().tile().get_height() != 32 &&
        prim::debug::get_or("FP32_TINY", "") != "native") {
        refuse("a float32 activation in " + std::to_string(a.tensor_spec().tile().get_height()) +
               "x32 tiles is not served yet (open, DESIGN 2.59: ttnn's typecast / untilize of these tiles is wrong on "
               "Blackhole, and the native read is not validated); pass 32x32 tiles, or fallback=True (ttnn.matmul "
               "reads them correctly)");
    }
    // NAT-4: transpose_a is read in place by the 1D / 2D programs (the tt in0 sender's swapped tile strides, the tiles
    // transposed in compute, as tt-metal's 1D / 2D) for an interleaved [K, M] input in 32x32 tiles, one batch, an
    // interleaved output; other transposed inputs (sharded, tiny tiles, batched) are transposed first
    bool tra_native = false;
    if (transpose_a) {
        bool lead1 = true;
        for (size_t i = 0; i + 2 < a.logical_shape().rank(); ++i) {
            lead1 = lead1 && a.logical_shape()[i] == 1;
        }
        const MemoryConfig wmc0 =
            output.has_value() ? output->memory_config() : memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
        tra_native = lead1 && layout->batch == 1 && !sharded(a.memory_config()) && !sharded(wmc0) &&
                     a.tensor_spec().tile().get_height() == 32 && a.tensor_spec().tile().get_width() == 32;
        if (!tra_native) {
            a = keep(ttnn::transpose(a, -2, -1, interleaved(a.memory_config().buffer_type())));
            io.push_back("in0: transpose_a (transpose; native only for an interleaved 32x32-tile input of one batch "
                         "with an interleaved output)");
        }
    }
    // (GCL4: a two-tensor input's sharded parts are read in place, DRAM ones included)
    if (sharded(a.memory_config()) && a.memory_config().buffer_type() != BufferType::L1 && !a2_in.has_value()) {
        a = keep(ttnn::to_memory_config(a, ttnn::DRAM_MEMORY_CONFIG));
        io.push_back("in0: " + mc_name(a_in.memory_config()) + " -> DRAM interleaved (to_memory_config)");
    }
    const ttnn::Shape lshape = a.logical_shape(), pshape = a.padded_shape();
    const size_t rank = lshape.rank();
    const uint32_t th = a.tensor_spec().tile().get_height();
    // NAT5: with in0_column_offset a is wider than K; matmul() checks the window (tile-aligned, inside a's width)
    const uint32_t a_K = coff.has_value() ? layout->K
                         : a2_in.has_value() ? layout->K  // (GCL4: the two tensors' K, checked above)
                                             : (tra_native ? lshape[-2] : lshape[-1]);
    // NWT: K is compared in whole tiles, as tt-metal's matmul (validate_matmul_matrix_dimensions: Kt of the padded
    // shapes): a logical K that is not a multiple of 32 (gemma4-26B's MoE combine, K = 8) runs on the padded tile, whose
    // padding is zero in both operands as tt-metal assumes. layout->K is the weight's padded K.
    if ((a_K + 31) / 32 * 32 != layout->K) {
        refuse("input K = " + std::to_string(a_K) + " does not match weight K = " + std::to_string(layout->K));
    }
    uint32_t B = 1;
    for (size_t i = 0; i + 2 < rank; ++i) {
        B *= lshape[i];
    }
    const uint32_t M = tra_native ? lshape[-1] : lshape[-2], Mp = tra_native ? pshape[-1] : pshape[-2];
    // NAT round 3: a batched weight [B, K, N] pairs batch b of the input with matrix b (no fold)
    if (layout->batch > 1 && B != layout->batch) {
        refuse("input batch " + std::to_string(B) + " does not match the batched weight's " + std::to_string(layout->batch));
    }
    const bool fold = B > 1 && layout->batch == 1;
    if (fold) {  // [..., M, K] against one weight: the batches' tile rows are one [B Mp, K] matrix (a view)
        ttnn::Shape f(lshape);
        for (size_t i = 0; i + 2 < rank; ++i) {
            f[i] = 1;
        }
        f[rank - 2] = B * Mp;
        f[rank - 1] = pshape[-1];
        ttnn::Shape fl(f);
        fl[rank - 1] = lshape[-1];
        a = view_as(a, fl, f);
        io.push_back("in0: batch " + std::to_string(B) + " folded into M (" + std::to_string(B) + " x " +
                     std::to_string(Mp) + " rows, view)");
    }
    // GCL4 (two-tensor input): the suffix as the prefix (folded by the same view; its own K)
    std::optional<Tensor> a2;
    if (a2_in.has_value()) {
        a2 = *a2_in;
        if (fold) {
            const auto& l2 = a2_in->logical_shape();
            const auto& p2 = a2_in->padded_shape();
            ttnn::Shape f(l2);
            for (size_t i = 0; i + 2 < rank; ++i) {
                f[i] = 1;
            }
            f[rank - 2] = B * Mp;
            f[rank - 1] = p2[-1];
            ttnn::Shape fl(f);
            fl[rank - 1] = l2[-1];
            a2 = view_as(*a2_in, fl, f);
        }
    }
    const uint32_t Mc = fold ? B * Mp : M;  // the M matmul() sees
    const uint32_t Mt = (Mc + th - 1) / th;
    if (sharded(a.memory_config()) && !a2_in.has_value() &&
        (layout->batch > 1 ? a.memory_config().buffer_type() != BufferType::L1
                           : !shards_ok(a.memory_config(), Mt, layout->Kt, th))) {
        // (NAT-13: the batched mode reads an L1-sharded activation in place through its TensorAccessor)
        try {
            a = keep(ttnn::to_memory_config(a, ttnn::L1_MEMORY_CONFIG));
        } catch (const std::exception&) {
            a = keep(ttnn::to_memory_config(a, ttnn::DRAM_MEMORY_CONFIG));
        }
        io.push_back("in0: " + mc_name(a_in.memory_config()) + " with a shard spec the gather does not read -> " +
                     mc_name(a.memory_config()) + " (to_memory_config)");
    }

    // ---- output: what matmul() writes, and what the caller asked for
    const uint32_t out_N = pair ? layout->n_half : layout->N;
    const uint32_t out_Nt = pair ? layout->Nt / 2 : layout->Nt;
    MemoryConfig want_mc = output.has_value() ? output->memory_config() : memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    if (sharded(want_mc) && !want_mc.shard_spec().has_value() && !want_mc.nd_shard_spec().has_value() &&
        !(want_mc.buffer_type() == BufferType::L1 && want_mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED)) {
        refuse("a " + mc_name(want_mc) +
               " output memory_config needs a shard spec (only L1 WIDTH_SHARDED is derived: tt-metal's DRAM-sharded "
               "matmul output layout)");
    }
    if (want_mc.buffer_type() == BufferType::DRAM && want_mc.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED) {
        refuse("a DRAM BLOCK_SHARDED output is not supported by ttnn (use WIDTH / HEIGHT_SHARDED or ND sharding)");
    }
    // the kernels pack every float dtype from the fp32 Dst (NAT, IO-1) in 32x32 tiles; block-float outputs in tiny
    // tiles, or with a bias added after the call (rounded once, after the add), are packed bf16 and converted
    const bool bfp_out = out_dt == DataType::BFLOAT8_B || out_dt == DataType::BFLOAT4_B;
    // NAT: a bias the kernels can fuse (BANDS / GATHER / 2D / 1D, when the planner picks them): one bf16 tile row [N] in 32x32
    // tiles, interleaved, an interleaved output; matmul() reports whether it fused it (else: added after, below)
    bool bias_try = false;
    if (bias.has_value()) {
        const auto& bs = bias->logical_shape();
        uint64_t lead = 1;
        for (size_t i = 0; i + 1 < bs.rank(); ++i) {
            lead *= bs[i];
        }
        const auto bt = bias->tensor_spec().tile();
        // NAT6 (R9b): with th-row input tiles (th < 32) the bias in the same th x 32 tiles is fused too (the tiny-tile
        // BANDS plans' bias CB in the input's tiles), as tt-metal fuses it (get_post_process_bias: padded[-2] == th)
        bias_try = (!pair || f22) && lead == 1 && layout->batch == 1 && bs[-1] == layout->N &&
                   bias->layout() == Layout::TILE && bt.get_height() == th && bt.get_width() == layout->tw &&
                   // NAT: any float bias dtype (its CB format), interleaved or sharded (the kernels read it through
                   // its TensorAccessor), with any output placement
                   (bias->dtype() == DataType::BFLOAT16 || bias->dtype() == DataType::BFLOAT8_B ||
                    bias->dtype() == DataType::BFLOAT4_B || bias->dtype() == DataType::FLOAT32) &&
                   bias->is_allocated() && bias->storage_type() == StorageType::DEVICE &&
                   // (NAT6: tiny-tile bias pages in bf16 / fp32; block-float tiny pages are not validated)
                   (th == 32 || bias->dtype() == DataType::BFLOAT16 || bias->dtype() == DataType::FLOAT32);
    }
    // NAT6 (R9b / R9d): a bias added after the call goes through ttnn::add (binary_ng), which takes 32x32 tiles only and
    // adds an integer bias wrongly; refused here, before anything runs (it failed inside ttnn::add after the matmul had
    // run). tt-metal's linear fails on the same configurations (binary_ng 32x32 TT_FATAL; integer bias: PCC 0.40 / nan,
    // exabox 291640)
    if (bias.has_value() && !bias_try) {
        if (!is_float(bias->dtype())) {
            refuse(std::string("bias dtype must be a float type (bfloat16, float32, bfloat8_b, bfloat4_b), got ") +
                   dt_name(bias->dtype()) + " (tt-metal's linear adds it wrongly on Blackhole)");
        }
        const auto bt = bias->tensor_spec().tile();
        if (th != 32) {
            // (NAT11 hotfix 2: the 16x32 retile that ran the call on 32x32 tiles here returned wrong data, defect T-3:
            // refused like every tiny-tile bias that cannot be fused)
            refuse("a bias with " + std::to_string(th) + "x32-tile input is fused only as a [1, N] row in the input's " +
                   std::to_string(th) + "x32 tiles (as tt-metal); any other bias would be added after the call, which "
                   "ttnn's eltwise add refuses for tiny tiles (tt-metal's linear fails the same way)");
        }
        if (bias->layout() == Layout::TILE && (bt.get_height() != 32 || bt.get_width() != 32)) {
            refuse("a bias in " + std::to_string(bt.get_height()) + "x" + std::to_string(bt.get_width()) +
                   " tiles with 32x32-tile input: ttnn's eltwise add takes 32x32 tiles only (tt-metal's linear fails the "
                   "same way); pass the bias in 32x32 tiles or row-major");
        }
    }
    // GCL5 (C9): an addcmul the 2D plan applies (else refused: no ttnn.addcmul after the call): 32x32 tiles, no
    // batched weight, interleaved input, the bias fused too when there is one (tt's order: the bias before the
    // ternary), operands in 32x32 tiles of a float dtype; a [.., M, N] as the output, b that or one row [1, N] (every
    // leading dim 1)
    bool tern_try = false;
    if (tern.has_value()) {
        auto ok_op = [&](const Tensor& t, bool row_ok) {
            const auto& sh = t.logical_shape();
            const auto tt_ = t.tensor_spec().tile();
            const uint64_t rows = sh[-1] ? sh.volume() / sh[-1] : 0;
            return t.layout() == Layout::TILE && tt_.get_height() == 32 && tt_.get_width() == 32 && is_float(t.dtype()) &&
                   sh[-1] == out_N && (rows == uint64_t(B) * M || (row_ok && rows == 1));
        };
        tern_try = th == 32 && !pair && layout->batch == 1 && (!bias.has_value() || bias_try) && !tra_native &&
                   !sharded(a.memory_config()) && ok_op(tern->a, false) && ok_op(tern->b, true);
        if (!tern_try) {  // (the native bar: no ttnn.addcmul after the call; none of these is a tt-metal-accepted call)
            refuse("the fused addcmul is applied by the 2D program only: 32x32-tile interleaved input, no batched "
                   "weight or transpose_a, a fused bias, operands [..., M, N] (b: or [1, N]) in 32x32 tiles");
        }
    }
    // (NAT-4: a block-float output in 16-row tiles is packed by the tiny-tile plans in 64 B-aligned CB slots; 8-row
    // block-float outputs stay bf16 + typecast)
    const DataType core_dt =
        (bfp_out && (th == 8 || (bias.has_value() && !bias_try))) ? DataType::BFLOAT16 : out_dt;
    const bool dt_native = out_dt == core_dt;
    // NAT11 (DESIGN 2.59, SUPPORT_MATRIX tt-metal defects): a dtype conversion of a tiny-tile result (ttnn::typecast,
    // or the dtype change inside to_memory_config / copy) is never run: ttnn's typecast of th x 32 tiles allocates its
    // output in 32x32 tiles (ceil(M / 32) row tiles) but writes one 32x32 page per input tile, 32 / th times the
    // buffer, overwriting the next DRAM buffer (QB2 292896: a later call's input changed, 32 / 448 / 192 pages).
    // Refused before the matmul runs
    if (!dt_native && th != 32) {
        refuse(std::string("a ") + dt_name(out_dt) + " output from a " + std::to_string(th) +
               "x32-tile input is not supported: it would be converted from bfloat16 by ttnn::typecast, which writes "
               "past its output buffer for " + std::to_string(th) + "x32 tiles on Blackhole (DRAM corruption); pass "
               "dtype=ttnn.bfloat16 or ttnn.float32, 16x32 / 32x32 tiles, or fallback=True");
    }
    // (with a bias the matmul writes interleaved: the add then runs on interleaved operands, and a sharded result is
    // made by one to_memory_config after it)
    const bool mc_native = (layout->batch > 1 ? (!sharded(want_mc) || want_mc.buffer_type() == BufferType::L1)
                                               : out_native(want_mc, Mt, out_Nt, th)) &&
                           !(bias.has_value() && !bias_try && sharded(want_mc));
    // a preallocated output matmul() writes in place: the default output's shape, dtype, tile and a native placement
    bool out_inplace = false;
    if (output.has_value()) {
        const auto& os = output->logical_shape();
        bool ok = os.rank() == rank && os[-1] == out_N && os[-2] == M;
        for (size_t i = 0; ok && i + 2 < rank; ++i) {
            ok = os[i] == lshape[i];
        }
        if (!ok) {
            std::string want = "[";
            for (size_t i = 0; i + 1 < rank; ++i) {
                want += std::to_string(i + 2 == rank ? M : lshape[i]) + ", ";
            }
            refuse("output_tensor must be " + want + std::to_string(out_N) + "] (the input's leading dims and M, the "
                   "weight's N)");
        }
        if (output->layout() != Layout::TILE && output->layout() != Layout::ROW_MAJOR) {
            refuse("output_tensor must be in TILE or ROW_MAJOR layout");
        }
        if (!is_float(output->dtype())) {
            refuse(std::string("output_tensor dtype must be a float type, got ") + dt_name(output->dtype()));
        }
        const auto ot = output->tensor_spec().tile();
        // NAT6 (R12a): with a bias the kernels fuse (bias_try: every plan family fuses a row bias) the call writes in
        // place too; a bias added after (not fusable) is added into output_tensor in place (below)
        out_inplace = (!bias.has_value() || bias_try) && output->layout() == Layout::TILE && output->dtype() == core_dt &&
                      ot.get_height() == th && ot.get_width() == layout->tw && mc_native && out_dt == output->dtype();
    }
    // NAT12b (DESIGN.md "Row-major output"): program_config.untilize_out, or a ROW_MAJOR output_tensor, written row-major
    // by the 1D / 2D programs (compute's untilize pass, row-page writers) on interleaved I/O in 32x32 tiles, one weight
    // matrix, bf16 / fp32 out, every batch's rows whole tiles; elsewhere the tiled result is converted after (to_layout,
    // recorded; tt-metal's own untilize_out is wrong on BH, SUPPORT_MATRIX tt defects)
    const bool want_rm = (untilize_out && !output.has_value()) ||
                         (output.has_value() && output->layout() == Layout::ROW_MAJOR);
    // NAT17 (head merge with NAT8): a weight in 32x16 tiles has its output in [32, 16] tiles: the row-major pass and
    // writers take 32x32 tiles, and ttnn's untilize of [32, 16] tiles is wrong on Blackhole (NAT8, DESIGN 2.73), so no
    // route converts it either (tt-metal's untilize_out is wrong on BH in every case it takes, T-10)
    if (want_rm && layout->tw != 32) {
        refuse("a row-major output (untilize_out / a ROW_MAJOR output_tensor) with a weight in 32x16 tiles is not "
               "supported (DESIGN 2.73); use 32x32 weight tiles or a TILE output");
    }
    const bool rm = want_rm && !sharded(want_mc) && !sharded(a.memory_config()) && th == 32 && layout->batch == 1 &&
                    !pair && !transpose_a && (out_dt == DataType::BFLOAT16 || out_dt == DataType::FLOAT32) &&
                    core_dt == out_dt && (!bias.has_value() || bias_try) && (!fold || M % 32 == 0) &&
                    (!output.has_value() || output->dtype() == out_dt) && !tern.has_value() &&  // (NAT17: no addcmul)
                    !a2.has_value();  // (NAT20: a GCL4 two-tensor input keeps the tiled route + to_layout, not tested)
    if (rm && output.has_value()) {
        out_inplace = true;
    }
    bool post0 = !dt_native || !mc_native || (output.has_value() && !out_inplace) || (want_rm && !rm);
    // matmul()'s own output: the requested placement where it writes that natively, else interleaved in the requested
    // buffer type (DRAM for a DRAM-sharded request)
    const MemoryConfig core_mc = mc_native ? want_mc : interleaved(want_mc.buffer_type());
    std::optional<Tensor> core_out;
    if (out_inplace) {
        core_out = fold ? view_as(*output, [&] {
            ttnn::Shape s(lshape);
            for (size_t i = 0; i + 2 < rank; ++i) s[i] = 1;
            s[rank - 2] = B * Mp;
            s[rank - 1] = out_N;
            return s;
        }(), [&] {
            ttnn::Shape s(output->padded_shape());
            for (size_t i = 0; i + 2 < rank; ++i) s[i] = 1;
            s[rank - 2] = B * Mp;
            return s;
        }())
                        : *output;
    }
    // act(x W + b): the activation after the bias (a bias matmul() may fuse goes with it; it drops both if it cannot)
    const auto core_act = (bias.has_value() && !bias_try) ? std::nullopt : activation;
    std::optional<Tensor> yc;
    bool rm_native = rm;  // NAT13: matmul() reports whether its priced route wrote the row-major output
    try {
        const BiasAfterScope bias_after_scope;  // GCL4: an unfused bias is added below (bias_after), with the activation
        // (F22: on 2D; GCL4: a two-tensor input too, read by the 2D program's own in0 sender)
        const auto force_c = (f22 || a2.has_value()) ? std::optional<std::string>(force.value_or("2D")) : force;
        const ActAfterScope act_after_scope;    // NAT13: a UNARY activation priced cheaper after the call (below)
        yc = matmul(a, w, layout, core_act, dt_of(core_dt), core_mc, core_out, force_c, kernel_dir, arg_tables,
                    bias_try ? bias : std::nullopt, tra_native, coff, nullptr, rm, &rm_native,
                    tern_try ? tern : std::nullopt, a2);
    } catch (const std::invalid_argument&) {
        if (th == 32 || !allow_tiny || force.has_value()) {
            throw;
        }
        if (th != 16 || a.dtype() == DataType::BFLOAT8_B || a.dtype() == DataType::BFLOAT4_B) {
            // 8-row tiles, block-float 16-row tiles: no correct device retile (see above)
            refuse("no plan reads " + std::to_string(th) + "x32-tile " + dt_name(a.dtype()) + " inputs at M = " +
                   std::to_string(M) + " for this weight (no BANDS shape fits its L1 room), "
                   "and ttnn cannot retile them on device correctly: pass 32x32 tiles");
        }
        // 16-row tiles the planner has no plan for at this M and weight (no BANDS shape fits the L1 room): nothing ran
        // yet. NAT11 hotfix 2: the call is not retried on 32x32 tiles (the 16x32 retile returned wrong data, T-3)
        refuse_retile16(M);
    }
    Tensor y = *yc;
    // NAT13 (DESIGN.md "Native epilogue: two routes"): the plan priced cheaper with its UNARY activation run after the
    // call by one ttnn.unary_chain over the grid (an expensive op on few output tiles per core): applied here, in place
    if (core_act.has_value() && last_act_after(*layout)) {
        const auto u = unary_of(*core_act);
        ttnn::unary_chain(y, {u}, y.memory_config(), y);
        io.push_back("activation " + *core_act + " after the call by ttnn.unary_chain (priced cheaper than fused)");
    }
    // NAT: the bias still to add (none when the kernels fused it)
    const bool bias_after = bias.has_value() && !(bias_try && last_bias_fused(*layout));
    // GCL4 (F22): with SwiGLU the bias is fused before the fold or not at all (a bias added after the fold is wrong)
    TT_FATAL(!(pair && bias_after), "automatmul: internal: a bias with SwiGLU was not fused by the 2D plan");
    TT_FATAL(!rm_native || !bias_after, "automatmul: a row-major output's plan did not fuse its bias");
    if (rm && !rm_native) {  // NAT13: the tiled route was priced cheaper (plan + to_layout): converted below, recorded
        io.push_back("out: row-major by the tiled plan + to_layout (priced cheaper than the native 1D / 2D row-major "
                     "plan)");
        if (output.has_value()) {
            out_inplace = false;  // (matmul() wrote its own tiled tensor: copied into output_tensor below)
        }
        post0 = true;
    }
    // GCL5 (C9): the kernels applied the addcmul (the planners offer only the 2D plans that do; checked)
    TT_FATAL(!tern.has_value() || last_tern_fused(*layout), "automatmul: internal: the fused addcmul was not applied");
    const bool post = post0 || bias_after;
    if (out_inplace) {
        for (auto& t : temps) {
            t.deallocate(true);
        }
        if (bias_after) {  // NAT6 (R12a): a plan that did not fuse the bias: added into output_tensor in place
            ttnn::add(*output, *bias, std::nullopt, output->memory_config(), *output, post_acts);
            io.push_back(std::string("bias: added after the matmul into output_tensor (add") +
                         (post_acts.empty() ? ")" : " with the activation)"));
        }
        set_last_io(*layout, io);
        return *output;
    }
    if (fold) {  // back to [..., M, N]: the batches' padded rows are the view's padding
        ttnn::Shape l(lshape), p(pshape);
        l[rank - 1] = out_N;
        p[rank - 1] = y.padded_shape()[-1];
        y = view_as(y, l, p);
    }
    for (auto& t : temps) {
        t.deallocate(true);
    }
    if (!post) {
        set_last_io(*layout, io);
        return y;
    }
    if (bias_after) {
        const auto& acts = post_acts;
        // (a sharded result the plan wrote without its bias: the add on an interleaved copy, then back)
        const bool y_sh = sharded(y.memory_config());
        Tensor yi = y_sh ? ttnn::to_memory_config(y, interleaved(y.memory_config().buffer_type())) : y;
        Tensor yb = ttnn::add(yi, *bias, std::nullopt, yi.memory_config(), std::nullopt, acts);
        if (y_sh) {
            Tensor ys = ttnn::to_memory_config(yb, y.memory_config());
            yb.deallocate(true);
            yi.deallocate(true);
            yb = ys;
        }
        y.deallocate(true);
        y = yb;
        io.push_back(std::string("bias: added after the matmul (add") + (acts.empty() ? ")" : " with the activation)"));
    }
    Tensor out = y;
    if (output.has_value()) {
        if (output->layout() == Layout::ROW_MAJOR) {
            Tensor r = ttnn::to_layout(y, Layout::ROW_MAJOR, output->dtype());
            ttnn::copy(r, *output);
            r.deallocate(true);
        } else {
            try {
                ttnn::copy(y, *output);
            } catch (const std::exception&) {  // a placement the copy op does not write: the memory-config op
                ttnn::to_memory_config(y, output->memory_config(), output->dtype(), *output);
            }
        }
        y.deallocate(true);
        io.push_back("out: into the preallocated " + mc_name(output->memory_config()) + " " + dt_name(output->dtype()) +
                     " output_tensor (copy)");
        out = *output;
    } else if (!mc_native) {
        out = ttnn::to_memory_config(y, want_mc, dt_native ? std::nullopt : std::optional<DataType>(out_dt));
        if (out.buffer() != y.buffer()) {
            y.deallocate(true);
        }
        io.push_back("out: " + mc_name(core_mc) + " -> " + mc_name(want_mc) +
                     (dt_native ? "" : std::string(", ") + dt_name(core_dt) + " -> " + dt_name(out_dt)) +
                     " (to_memory_config)");
    } else if (!dt_native) {
        out = ttnn::typecast(y, out_dt);
        y.deallocate(true);
        io.push_back(std::string("out: ") + dt_name(core_dt) + " -> " + dt_name(out_dt) + " (typecast)");
    }
    if (want_rm && !rm_native && !output.has_value()) {  // NAT12b: a row-major result the programs do not write
        Tensor r = ttnn::to_layout(out, Layout::ROW_MAJOR);
        out.deallocate(true);
        out = r;
        if (!rm) {
            io.push_back("out: untilize_out -> row-major (to_layout; native only for interleaved 32x32-tile I/O, one "
                         "weight matrix, bf16 / fp32 out)");
        }
    }
    set_last_io(*layout, io);
    return out;
}

}  // namespace io_detail

Tensor matmul_io(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    const std::optional<std::string>& force,
    const std::string& kernel_dir,
    bool arg_tables,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    std::optional<uint32_t> in0_column_offset,
    bool untilize_out,
    const std::optional<Tern>& tern,
    const std::optional<Tensor>& a2) {
    auto lay = layout;
    if (sub_device_id.has_value()) {  // NAT-4: plan and run on the sub-device's worker rectangle
        const auto cores = a.device()->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id);
        lay = io_detail::sub_view(layout, cores);
    }
    Tensor y = io_detail::io_impl(a, w, lay, activation, dtype, memory_config, output, bias, transpose_a, force,
                                  kernel_dir, arg_tables, {}, true, in0_column_offset, untilize_out, tern, a2);
    if (lay != layout) {
        share_last(*lay, *layout);
    }
    return y;
}

}  // namespace ttnn::experimental::automatmul
