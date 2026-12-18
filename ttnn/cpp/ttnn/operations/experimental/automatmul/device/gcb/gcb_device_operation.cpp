// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul GCB device operation and host entry (gcb_device_operation.hpp; DESIGN.md 2.64).

#include "gcb_device_operation.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/workload/legacy/host_api.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/host_api.hpp>
#else
#include <tt-metalium/host_api.hpp>
#endif
#if __has_include(<tt-metalium/workload/legacy/circular_buffer.hpp>)
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#else
#include <tt-metalium/circular_buffer.hpp>
#endif

#include "../../automatmul.hpp"
#include "../amm_debug.hpp"
#include "../amm_dram_audit.hpp"
#include "../amm_hw.hpp"
#include "../arg_tables.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn::experimental::prim::automatmul::gcb {

namespace {

[[noreturn]] void refuse(const std::string& m) { throw std::invalid_argument("automatmul: global_cb: " + m); }

void combine(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

Fidelity fid_of(const std::string& f) {
    if (f == "LoFi") {
        return Fidelity::LoFi;
    }
    if (f == "HiFi2") {
        return Fidelity::HiFi2;
    }
    if (f == "HiFi4") {
        return Fidelity::HiFi4;
    }
    refuse("math_fidelity must be LoFi, HiFi2 or HiFi4, got " + f);
}

bool is_tile32(const Tensor& t) {
    const auto tile = t.tensor_spec().tile();
    return t.layout() == tt::tt_metal::Layout::TILE && tile.get_height() == 32 && tile.get_width() == 32;
}

GcbProgramIo program_io(const GcbParams& attrs, const GcbInputs& t, const Tensor& output) {
    GcbProgramIo io;
    auto* dev = t.a.device();
    io.ring = tt::tt_metal::corerange_to_cores(t.a.shard_spec()->grid, std::nullopt, true);
    for (const auto& c : io.ring) {
        io.ring_noc.push_back(dev->worker_core_from_logical_core(c));
    }
    io.a_addr = static_cast<uint32_t>(t.a.mesh_buffer().address());
    io.a_fmt = tt::tt_metal::datatype_to_dataformat_converter(t.a.dtype());
    io.w_fmt = attrs.shape.w_fmt;
    io.o_fmt = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    io.gcb = &*attrs.gcb;
    io.out_buffer = output.buffer();
    io.kernel_dir = attrs.kernel_dir;
    return io;
}

}  // namespace

void GcbDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(attrs.gcb.has_value(), "automatmul GCB: no global circular buffer");
    TT_FATAL(t.a.is_allocated() && t.output.is_allocated(), "automatmul GCB: unallocated io tensor");
    TT_FATAL(t.a.device() == t.output.device(), "automatmul GCB: io on different devices");
}

GcbProgramFactory::cached_program_t GcbProgramFactory::create(const GcbParams& attrs, const GcbInputs& t, Tensor& output) {
    argtab::refuse_in_capture(t.a.device(), "a new program");  // USE (DESIGN §2.40)
    const auto io = program_io(attrs, t, output);
    auto pd = build_gcb_program(attrs.shape, attrs.plan, io);
    // KRN (DESIGN.md 2.41): the launch check of every built program; this one has no DRAM traffic of its own (the
    // audit's DRAM-free kernels), so it passes the door / lock / fence rules by construction, fabric bit or not
    guard::dram::check_program_all_tables(pd, "global_cb program", true);
    tt::tt_metal::Program program{pd};
    shared_variables_t sv;
    sv.ring = io.ring;
    for (const auto& c : program.circular_buffers()) {
        if (c->buffer_indices().contains(static_cast<uint8_t>(kCbOut))) {
            sv.out_cb = c->id();
        }
    }
    return cached_program_t{std::move(program), std::move(sv)};
}

void GcbProgramFactory::override_runtime_arguments(
    cached_program_t& cached, const GcbParams&, const GcbInputs& t, Tensor& output) {
    auto& program = cached.program;
    const auto& sv = cached.shared_variables;
    const uint32_t a_addr = static_cast<uint32_t>(t.a.mesh_buffer().address());
    for (const auto& c : sv.ring) {
        tt::tt_metal::GetRuntimeArgs(program, 0, c)[0] = a_addr;  // gcb_in0: kernel 0, arg 0
    }
    tt::tt_metal::UpdateDynamicCircularBufferAddress(program, sv.out_cb, *output.buffer());
}

Tensor gcb_matmul(
    const Tensor& a,
    const Tensor& w,
    const tt::tt_metal::experimental::GlobalCircularBuffer& global_cb,
    const std::optional<std::string>& activation,
    const std::optional<tt::tt_metal::DataType>& dtype,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::string& fidelity,
    bool dst_fp32,
    bool act_exact,
    const std::string& kernel_dir,
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id,
    GcbInfo* info) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::TensorMemoryLayout;
    namespace amm = ttnn::experimental::automatmul;
    auto* dev = a.device();
    if (dev == nullptr || w.device() != dev) {
        refuse("the activation and the weight must be on the same device");
    }
    // the activation: tt-metal's gather_in0 ring input: L1 WIDTH_SHARDED, 32x32 tiles, shard i on ring core i
    const auto& amc = a.memory_config();
    if (!is_tile32(a) || amc.buffer_type() != BufferType::L1 || amc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
        !a.shard_spec().has_value()) {
        refuse("the activation must be L1 WIDTH_SHARDED in 32x32 tiles (tt-metal's gather_in0 ring input), got " +
               std::string(a.layout() == tt::tt_metal::Layout::TILE ? "TILE " : "ROW_MAJOR ") +
               (amc.buffer_type() == BufferType::L1 ? "L1" : "DRAM") + " " +
               std::to_string(static_cast<int>(amc.memory_layout())));
    }
    const auto& ash = *a.shard_spec();
    if (ash.orientation != tt::tt_metal::ShardOrientation::ROW_MAJOR) {
        refuse("the activation's shards must be ROW_MAJOR (ring order = the shard grid's row-major core order)");
    }
    if (!is_tile32(w) || w.memory_config().buffer_type() != BufferType::DRAM) {
        refuse("the weight must be a DRAM tensor in 32x32 tiles (the prefetcher's DRAM-sharded weight)");
    }
    const auto ring = tt::tt_metal::corerange_to_cores(ash.grid, std::nullopt, true);
    const uint32_t R = ring.size();
    const auto& recv = global_cb.receiver_cores();
    for (const auto& c : ring) {
        if (!recv.contains(c)) {
            refuse("ring core " + c.str() + " (the activation's shard grid) is not a receiver of the global CB");
        }
    }
    if (sub_device_id.has_value()) {
        const auto wc = dev->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id);
        for (const auto& c : ring) {
            if (!wc.contains(c)) {
                refuse("ring core " + c.str() + " is outside sub_device_id's worker cores");
            }
        }
    }
    const auto& as = a.logical_shape();
    const auto& ws = w.logical_shape();
    if (ws.rank() < 2 || as.rank() < 2) {
        refuse("rank < 2");
    }
    for (int i = 0; i + 2 < int(ws.rank()); ++i) {
        if (ws[i] != 1) {
            refuse("a batched weight (tt-metal's gather_in0 takes one [K, N] weight per call)");
        }
    }
    const uint32_t K = as[-1], N = ws[-1];
    if (ws[-2] != K) {
        refuse("the activation's K " + std::to_string(K) + " != the weight's " + std::to_string(ws[-2]));
    }
    const uint32_t KB = ash.shape[1] / 32;
    const uint32_t MR = ash.shape[0] / 32;
    const uint32_t Mpad = a.padded_shape().volume() / a.padded_shape()[-1];
    if (ash.shape[0] != Mpad) {
        refuse("the activation's shard height " + std::to_string(ash.shape[0]) + " must be its whole (padded) M " +
               std::to_string(Mpad) + " (width-sharded, batch folded)");
    }
    const uint32_t KV = (K + 31) / 32;
    // the prefetcher's K block: round_up(weight shard rows in tiles, R) / R (dram_prefetcher compute_..._geometry)
    uint32_t w_kt = w.padded_shape()[-2] / 32;
    if (w.shard_spec().has_value()) {
        w_kt = w.shard_spec()->shape[0] / 32;
    }
    if ((w_kt + R - 1) / R != KB) {
        refuse("the prefetcher's K block (" + std::to_string((w_kt + R - 1) / R) + " tiles: the weight's " +
               std::to_string(w_kt) + " K tiles over the " + std::to_string(R) +
               "-core ring) differs from the activation's shard width (" + std::to_string(KB) + " tiles)");
    }
    if (KB * R < KV) {
        refuse("the ring's K (" + std::to_string(KB * R) + " tiles) is below the weight's K (" + std::to_string(KV) + ")");
    }
    // the output: L1 WIDTH_SHARDED on the ring, shard [M, W] (tt-metal's gather_in0 output)
    const auto omc = output_tensor.has_value() ? output_tensor->memory_config()
                                               : memory_config.value_or(tt::tt_metal::MemoryConfig{});
    if (omc.buffer_type() != BufferType::L1 || omc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
        !omc.shard_spec().has_value()) {
        refuse("memory_config must be L1 WIDTH_SHARDED on the activation's ring (tt-metal's gather_in0 output must be "
               "sharded)");
    }
    const auto& osh = *omc.shard_spec();
    if (tt::tt_metal::corerange_to_cores(osh.grid, std::nullopt, true) != ring ||
        osh.orientation != tt::tt_metal::ShardOrientation::ROW_MAJOR || osh.shape[0] != ash.shape[0]) {
        refuse("the output must be ROW_MAJOR width-sharded on the activation's ring cores with its shard height");
    }
    const uint32_t W = osh.shape[1] / 32;
    if (W == 0 || W * R * 32 < N) {
        refuse("the output's shards (" + std::to_string(R) + " x " + std::to_string(W * 32) +
               " columns) do not cover N " + std::to_string(N));
    }
    const auto& mapping = global_cb.sender_receiver_core_mapping();
    const uint32_t rpb = mapping.empty() ? 1u : mapping.front().second.num_cores();
    // the weight's columns per receiver as the prefetcher splits them: its DRAM shard width / receivers per sender
    if (w.shard_spec().has_value()) {
        const uint32_t wbank = w.shard_spec()->shape[1] / 32;
        if (wbank % rpb != 0 || wbank / rpb != W) {
            refuse("the prefetcher gives each receiver " + std::to_string(wbank) + " / " + std::to_string(rpb) +
                   " weight columns (its shard width / receivers per sender), the output shard has " +
                   std::to_string(W) + " tiles");
        }
    }
    GcbShape s;
    s.R = R;
    s.MR = MR;
    s.KB = KB;
    s.KV = KV;
    s.W = W;
    s.epi.idt = amm::dt_of(a.dtype());
    s.epi.odt = dtype.has_value() ? amm::dt_of(*dtype) : amm::dt_of(a.dtype());
    if (output_tensor.has_value()) {
        s.epi.odt = amm::dt_of(output_tensor->dtype());
    }
    const auto wdt = amm::dt_of(w.dtype());
    s.w_fmt = hw::dt_format(wdt);
    s.a_tb = hw::dt_tile_bytes(s.epi.idt, 32);
    s.w_tb = hw::dt_tile_bytes(wdt, 32);
    s.o_tb = hw::dt_tile_bytes(s.epi.odt, 32);
    s.gcb_pages = global_cb.size() / (KB * W * s.w_tb);
    s.rpb = rpb;
    {  // GCB5: the ring's rectangles (the program merges its cores into them)
        std::vector<CoreRange> rr;
        for (const auto& c : ring) {
            rr.emplace_back(c, c);
        }
        s.n_rects = uint32_t(std::max<size_t>(1, CoreRangeSet(rr).merge_ranges().ranges().size()));
    }
    s.fid = fid_of(fidelity);
    s.dst32 = dst_fp32;
    const auto key = hw::act_key(activation);
    if (hw::is_pair(key)) {
        refuse("SwiGLU needs automatmul's paired weight; the prefetcher's weight is tt-metal's");
    }
    s.epi.act = hw::act_variant(key, s.epi.odt, act_exact);
    const GcbPlan plan = plan_gcb(s);
    if (info != nullptr) {
        info->shape = s;
        info->plan = plan;
    }
    // the output
    Tensor out;
    ttnn::Shape oshape = as;
    oshape[oshape.rank() - 1] = N;
    const tt::tt_metal::TensorSpec ospec(
        oshape,
        tt::tt_metal::TensorLayout(
            amm::data_type_of(s.epi.odt),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, tt::tt_metal::Tile({32, 32})),
            omc));
    if (output_tensor.has_value()) {
        if (output_tensor->tensor_spec() != ospec) {
            refuse("output_tensor's spec differs from the call's output spec");
        }
        out = *output_tensor;
    } else {
        out = ttnn::create_device_tensor(ospec, dev);
    }
    GcbParams attrs;
    attrs.shape = s;
    attrs.plan = plan;
    attrs.gcb = global_cb;
    attrs.kernel_dir = kernel_dir;
    uint64_t h = 0x6CB0ULL;
    for (uint64_t v : {uint64_t(s.R), uint64_t(s.MR), uint64_t(s.KB), uint64_t(s.KV), uint64_t(s.W), uint64_t(s.a_tb),
                       uint64_t(s.w_tb), uint64_t(s.o_tb), uint64_t(s.gcb_pages), uint64_t(s.rpb), uint64_t(s.n_rects), uint64_t(s.fid),
                       uint64_t(s.dst32), uint64_t(s.epi.odt), uint64_t(s.epi.idt), uint64_t(s.w_fmt),
                       uint64_t(plan.spill), uint64_t(plan.sbh), uint64_t(plan.sbw), uint64_t(plan.kcb),
                       uint64_t(plan.ahead), uint64_t(global_cb.buffer_address()), uint64_t(global_cb.config_address()),
                       uint64_t(global_cb.size())}) {
        combine(h, v);
    }
    if (s.epi.act.has_value()) {
        combine(h, std::hash<std::string>{}(s.epi.act->op));
        combine(h, s.epi.act->p0);
        combine(h, s.epi.act->p1);
        combine(h, s.epi.act->p2);
    }
    combine(h, std::hash<std::string>{}(kernel_dir));
    if (const std::string dk = debug::key(); !dk.empty()) {  // the race hooks change the built program
        combine(h, std::hash<std::string>{}(dk));
    }
    combine(h, ttsl::hash::hash_objects_with_default_seed(a.logical_shape(), a.dtype(), a.memory_config(),
                                                         out.memory_config(), out.dtype()));
    attrs.hash = h;
    return ttnn::device_operation::launch<GcbDeviceOperation>(attrs, GcbInputs{a, out});
}

}  // namespace ttnn::experimental::prim::automatmul::gcb
