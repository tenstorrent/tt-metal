// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "automatmul.hpp"

#include <atomic>
#include <stdexcept>

#include <tt_stl/assert.hpp>

#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "ttnn/tensor/tensor_ops.hpp"
#include "device/amm_debug.hpp"
#include "device/amm_hw.hpp"
#include "device/l1s/l1s_geometry.hpp"

namespace ttnn::experimental::automatmul {

namespace {
std::atomic<uint64_t> g_generation{1};
}  // namespace

uint64_t generation() { return g_generation.load(std::memory_order_relaxed); }
void bump_generation() { g_generation.fetch_add(1, std::memory_order_relaxed); }

bool fabric_enabled(const ttnn::MeshDevice* d) {
    if (ttnn::experimental::prim::automatmul::debug::get_or("FABRIC_BIT", "") == "1") {
        return true;
    }
    if (d == nullptr || d->num_devices() <= 1) {
        return false;
    }
    return tt::tt_fabric::GetFabricConfig(*d) != tt::tt_fabric::FabricConfig::DISABLED;
}

ttnn::experimental::prim::automatmul::Dt dt_of(tt::tt_metal::DataType d) {
    using ttnn::experimental::prim::automatmul::Dt;
    switch (d) {
        case tt::tt_metal::DataType::BFLOAT16: return Dt::BF16;
        case tt::tt_metal::DataType::FLOAT32: return Dt::FP32;
        case tt::tt_metal::DataType::BFLOAT8_B: return Dt::BF8;
        case tt::tt_metal::DataType::BFLOAT4_B: return Dt::BF4;
        default: break;
    }
    throw std::invalid_argument("automatmul: dtype must be bfloat16, float32, bfloat8_b or bfloat4_b");
}

ttnn::experimental::prim::automatmul::Dt odt_of(const std::optional<tt::tt_metal::DataType>& d) {
    return d.has_value() ? dt_of(*d) : ttnn::experimental::prim::automatmul::Dt::BF16;
}

tt::tt_metal::DataType data_type_of(ttnn::experimental::prim::automatmul::Dt d) {
    using ttnn::experimental::prim::automatmul::Dt;
    switch (d) {
        case Dt::BF16: return tt::tt_metal::DataType::BFLOAT16;
        case Dt::FP32: return tt::tt_metal::DataType::FLOAT32;
        case Dt::BF8: return tt::tt_metal::DataType::BFLOAT8_B;
        case Dt::BF4: return tt::tt_metal::DataType::BFLOAT4_B;
    }
    return tt::tt_metal::DataType::BFLOAT16;
}

CallKey make_key(
    const Tensor& a,
    const std::optional<tt::tt_metal::MemoryConfig>& out_mc,
    bool preallocated,
    const std::string& activation,
    const std::optional<tt::tt_metal::DataType>& out_dtype) {
    const auto& spec = a.tensor_spec();
    return CallKey{
        .shape = a.logical_shape(),
        .dtype = a.dtype(),
        .layout = a.layout(),
        .tile_h = spec.tile().get_height(),
        .a_mc = a.memory_config(),
        .out_mc = out_mc,
        .preallocated = preallocated,
        .activation = activation,
        .out_dtype = out_dtype};
}

Tensor launch(
    const Tensor& a,
    const Tensor& w,
    const LaunchSpecs& launches,
    const tt::tt_metal::TensorSpec& out_spec,
    const std::optional<Tensor>& output) {
    TT_FATAL(!launches.empty(), "automatmul: a planned call has at least one program");
    Tensor out = output.has_value() ? *output : ttnn::create_device_tensor(out_spec, a.device());
    for (const auto& spec : launches) {
        ttnn::prim::automatmul_launch(a, w, out, *spec);
    }
    return out;
}

tt::tt_metal::TensorSpec bands_output_spec(
    const Tensor& a,
    const ttnn::experimental::prim::automatmul::WeightLayout& w,
    const ttnn::experimental::prim::automatmul::Epilogue& epi,
    uint32_t plan_tile_h,
    tt::tt_metal::BufferType out_buffer,
    bool rm) {
    namespace hw = ttnn::experimental::prim::automatmul::hw;
    ttnn::Shape shape = a.logical_shape();
    shape[shape.rank() - 1] = hw::is_pair(epi.act) ? w.n_half : w.N;
    const uint32_t th = std::max(plan_tile_h, a.tensor_spec().tile().get_height());
    using namespace tt::tt_metal;
    // NAT8 (DESIGN §2.73): [th, w.tw] tiles: a 32x16-tile weight's output in [th, 16] tiles (tt-metal's get_output_tile)
    return TensorSpec(
        shape,
        TensorLayout(
            data_type_of(epi.odt),
            rm ? PageConfig(Layout::ROW_MAJOR) : PageConfig(Layout::TILE, Tile({th, w.tw})),
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, out_buffer)));
}

// NAT-4 transpose_a: a is [..., K, M]: the output is [..., M, N] (32x32 tiles)
tt::tt_metal::TensorSpec tra_output_spec(
    const Tensor& a,
    const ttnn::experimental::prim::automatmul::WeightLayout& w,
    const ttnn::experimental::prim::automatmul::Epilogue& epi,
    tt::tt_metal::BufferType out_buffer) {
    namespace hw = ttnn::experimental::prim::automatmul::hw;
    ttnn::Shape shape = a.logical_shape();
    shape[shape.rank() - 2] = a.logical_shape()[-1];
    shape[shape.rank() - 1] = hw::is_pair(epi.act) ? w.n_half : w.N;
    using namespace tt::tt_metal;
    return TensorSpec(
        shape,
        TensorLayout(
            data_type_of(epi.odt), PageConfig(Layout::TILE, Tile({32, w.tw})),  // (NAT8: [32, w.tw])
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, out_buffer)));
}

Tensor automatmul_bands(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulBandsProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    uint32_t koff,
    uint32_t ktf,
    bool rm) {
    namespace prim = ttnn::experimental::prim::automatmul;
    prim::NativeLaunch L;
    L.config = config;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.rm = rm;  // NAT17 (NAT13-2): a row-major output (compute.cpp's untilize pass, astream_out's row pages)
    L.epi.koff = koff;  // NAT5: in0_column_offset (astream_out's Kt_in / AMM_IN_KOFF)
    L.epi.ktf = ktf;
    L.epi.odt = odt;
    L.epi.idt = dt_of(a.dtype());
    L.epi.bias = bias.has_value();
    L.epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    L.cb_room = cb_room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(bands_output_spec(a, *layout, L.epi, config.tile_h, out_buffer, rm), a.device());
    return ttnn::prim::automatmul_native_launch(a, w, out, L, std::nullopt, std::nullopt, bias);
}

Tensor automatmul_2d(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::vector<ttnn::experimental::prim::automatmul::Automatmul2DChunk>& chunks,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    uint32_t koff,
    uint32_t ktf,
    uint32_t nchunks,
    std::vector<Tensor>* chunk_outs,
    bool rm,
    const std::optional<Tensor>& tern_a,
    const std::optional<Tensor>& tern_b,
    uint32_t tern_sc,
    const std::optional<Tensor>& a2) {
    namespace prim = ttnn::experimental::prim::automatmul;
    TT_FATAL(!chunks.empty(), "automatmul 2D: no chunks");
    prim::NativeLaunch L;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = dt_of(a.dtype());
    L.epi.bias = bias.has_value();
    L.epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    L.epi.tra = transpose_a;  // NAT-4
    L.epi.koff = koff;        // NAT5: in0_column_offset
    L.epi.ktf = ktf;
    L.epi.rm = rm;  // NAT12b
    if (tern_a.has_value()) {  // GCL5 (C9): the fused addcmul (b one row: [.., 1, N] with every leading dim 1)
        TT_FATAL(tern_b.has_value(), "automatmul 2D: a fused addcmul needs a and b");
        L.epi.tern = true;
        L.epi.tern_brow = tern_b->logical_shape().volume() == uint64_t(tern_b->logical_shape()[-1]);
        L.epi.tadt = dt_of(tern_a->dtype());
        L.epi.tbdt = dt_of(tern_b->dtype());
        L.epi.tern_sc = tern_sc;
    }
    if (a2.has_value()) {  // GCL4 (two-tensor input): the prefix's K tiles (matmul() checked the shapes)
        L.epi.kspl = a.padded_shape()[-1] / 32;
    }
    L.cb_room = cb_room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    if (nchunks > 1) {  // GCL4 (C8): nchunks output tensors [..., M, N / nchunks], written by the one program
        TT_FATAL(!output.has_value() && !transpose_a && chunk_outs != nullptr && nchunks <= prim::kMaxOutChunks &&
                     layout->Nt % nchunks == 0,
                 "automatmul 2D: {} output chunks of N = {}", nchunks, layout->N);
        L.epi.ochunk = layout->Nt / nchunks;
        auto spec = bands_output_spec(a, *layout, L.epi, 32, out_buffer);
        ttnn::Shape sh = spec.logical_shape();
        sh[sh.rank() - 1] = L.epi.ochunk * 32;
        const tt::tt_metal::TensorSpec cspec(sh, spec.tensor_layout());
        chunk_outs->clear();
        for (uint32_t c = 0; c < nchunks; ++c) {
            chunk_outs->push_back(ttnn::create_device_tensor(cspec, a.device()));
        }
        const std::vector<Tensor> rest(chunk_outs->begin() + 1, chunk_outs->end());
        for (const auto& ch : chunks) {
            L.config = ch;
            ttnn::prim::automatmul_native_launch(a, w, chunk_outs->front(), L, std::nullopt, std::nullopt, bias,
                                                 std::nullopt, rest, tern_a, tern_b, a2);  // (GCL5: the addcmul too)
        }
        return chunk_outs->front();
    }
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(transpose_a ? tra_output_spec(a, *layout, L.epi, out_buffer)
                                                              : bands_output_spec(a, *layout, L.epi, a.tensor_spec().tile().get_height(), out_buffer, rm),
                                                  a.device());
    for (const auto& ch : chunks) {  // consecutive programs into one output (as the Python op runs them)
        L.config = ch;
        ttnn::prim::automatmul_native_launch(a, w, out, L, std::nullopt, std::nullopt, bias, std::nullopt, {}, tern_a,
                                             tern_b, a2);
    }
    return out;
}

Tensor automatmul_mlp(
    const Tensor& a,
    const Tensor& w_gu,
    const Tensor& w_dn,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_gu,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_dn,
    const ttnn::experimental::prim::automatmul::AutomatmulMlpProgramConfig& config,
    tt::tt_metal::BufferType out_buffer,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables) {
    namespace prim = ttnn::experimental::prim::automatmul;
    using namespace tt::tt_metal;
    prim::NativeLaunch L;
    L.config = config;
    L.weight = layout_gu;
    L.weight_hash = layout_gu->content_hash();
    L.weight2 = layout_dn;
    L.weight2_hash = layout_dn->content_hash();
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    const uint32_t th = a.tensor_spec().tile().get_height();
    ttnn::Shape hshape = a.logical_shape();
    hshape[hshape.rank() - 1] = layout_gu->n_half;
    Tensor hidden = ttnn::create_device_tensor(
        TensorSpec(
            hshape,
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE, Tile({th, 32})),
                MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::L1))),
        a.device());
    // TINY (DESIGN.md 2.71): the output in the input's tile shape, as phase B writes it (th-row tiles): the 32-row spec
    // it had took a 16-row output at M <= 16 by luck (a 16x32 tile is the top half of a 32x32 one) and garbled every
    // 8-row output (PCC 0.25-0.70, Galaxy 291686)
    TT_FATAL(config.phase_a.tile_h == th && config.phase_b.tile_h == th, "fused MLP: phases planned on {} / {}-row tiles, input {}",
             config.phase_a.tile_h, config.phase_b.tile_h, th);
    TT_FATAL(!output.has_value() || output->tensor_spec().tile().get_height() == th,
             "fused MLP: the output's tiles must be the input's ({} rows)", th);
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(bands_output_spec(a, *layout_dn, prim::Epilogue{}, th, out_buffer), a.device());
    Tensor y = ttnn::prim::automatmul_native_launch(a, w_gu, out, L, w_dn, hidden);
    hidden.deallocate(true);  // as _mlp._run_fused: the hidden activation lives for the call only
    return y;
}

Tensor automatmul_1d(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::Automatmul1DProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    bool transpose_a,
    uint32_t koff,
    uint32_t ktf,
    bool rm) {
    namespace prim = ttnn::experimental::prim::automatmul;
    prim::NativeLaunch L;
    L.config = config;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = dt_of(a.dtype());
    L.epi.bias = bias.has_value();
    L.epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    L.epi.tra = transpose_a;  // NAT-4
    L.epi.koff = koff;        // NAT5: in0_column_offset
    L.epi.ktf = ktf;
    L.epi.rm = rm;  // NAT12b
    L.cb_room = cb_room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(transpose_a ? tra_output_spec(a, *layout, L.epi, out_buffer)
                                                              : bands_output_spec(a, *layout, L.epi, a.tensor_spec().tile().get_height(), out_buffer, rm),
                                                  a.device());
    return ttnn::prim::automatmul_native_launch(a, w, out, L, std::nullopt, std::nullopt, bias);
}

Tensor automatmul_rows(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulRowsProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables,
    const std::optional<Tensor>& bias,
    uint32_t koff,
    uint32_t ktf,
    bool rm) {
    namespace prim = ttnn::experimental::prim::automatmul;
    prim::NativeLaunch L;
    L.config = config;
    L.epi.rm = rm;  // NAT17 (NAT13-2)
    L.epi.koff = koff;  // NAT5: in0_column_offset (astream_out's Kt_in / AMM_IN_KOFF)
    L.epi.ktf = ktf;
    L.epi.bias = bias.has_value();  // NAT5: ROWS fuses a row bias
    L.epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = dt_of(a.dtype());
    L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    L.cb_room = cb_room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    Tensor out = output.has_value()
                     ? *output
                     : ttnn::create_device_tensor(bands_output_spec(a, *layout, L.epi, 32, out_buffer, rm), a.device());
    return ttnn::prim::automatmul_native_launch(a, w, out, L, std::nullopt, std::nullopt, bias);
}

Tensor automatmul_gather(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulGatherProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    const tt::tt_metal::MemoryConfig& out_mc,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output,
    bool arg_tables,
    const std::optional<Tensor>& bias) {
    namespace prim = ttnn::experimental::prim::automatmul;
    prim::NativeLaunch L;
    L.config = config;
    L.weight = layout;
    L.weight_hash = layout->content_hash();
    L.epi.odt = odt;
    L.epi.idt = dt_of(a.dtype());
    L.epi.bias = bias.has_value();
    L.epi.bdt = bias.has_value() ? dt_of(bias->dtype()) : prim::Dt::BF16;
    L.epi.act = prim::hw::act_variant(prim::hw::act_key(activation), odt, layout->act_exact);
    L.cb_room = cb_room;
    L.kernel_dir = kernel_dir;
    L.arg_tables = arg_tables;
    L.fabric = fabric_enabled(a.device());  // FAB: the fabric bit (DESIGN.md 2.41 item 4)
    Tensor out = [&]() {
        if (output.has_value()) {
            return *output;
        }
        const uint32_t th = config.bands.tile_h;
        const auto& sh = a.logical_shape();
        const uint32_t Mt = (sh[sh.rank() - 2] + th - 1) / th;
        const uint32_t out_Nt = prim::hw::is_pair(L.epi.act) ? layout->Nt / 2 : layout->Nt;
        auto spec = bands_output_spec(a, *layout, L.epi, th, out_mc.buffer_type());
        if (out_mc.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
            const auto mc = prim::l1s::default_out_mc(
                a.memory_config(), out_mc, layout->Kt, out_Nt, Mt, th, layout->gx, layout->gy);
            spec = tt::tt_metal::TensorSpec(
                spec.logical_shape(),
                tt::tt_metal::TensorLayout(
                    spec.data_type(), tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, tt::tt_metal::Tile({th, layout->tw})),
                    mc));
        }
        return ttnn::create_device_tensor(spec, a.device());
    }();
    return ttnn::prim::automatmul_native_launch(a, w, out, L, std::nullopt, std::nullopt, bias);
}

std::optional<Tensor> Handle::run(
    const Tensor& a,
    const Tensor& w,
    const std::optional<tt::tt_metal::MemoryConfig>& out_mc,
    const std::string& activation,
    const std::optional<tt::tt_metal::DataType>& out_dtype,
    const std::optional<Tensor>& output) {
    const CallKey key = make_key(a, out_mc, output.has_value(), activation, out_dtype);
    const uint64_t gen = generation();
    for (const auto& e : entries_) {
        if (e.generation == gen && e.key == key) {
            return launch(a, w, e.launches, e.out_spec, output);
        }
    }
    return std::nullopt;
}

void Handle::insert(CallKey key, LaunchSpecs launches, tt::tt_metal::TensorSpec out_spec) {
    const uint64_t gen = generation();
    std::erase_if(entries_, [&](const Entry& e) { return e.generation != gen || e.key == key; });
    entries_.push_back(Entry{std::move(key), gen, std::move(launches), std::move(out_spec)});
}

}  // namespace ttnn::experimental::automatmul
