// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "automatmul_program_factory.hpp"

#include <array>
#include <unordered_map>

#if __has_include(<tt-metalium/workload/legacy/host_api.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/host_api.hpp>
#else
#include <tt-metalium/host_api.hpp>
#endif
#if __has_include(<tt-metalium/workload/legacy/circular_buffer.hpp>)  // NWT-3: the in-place in1 CB's address
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#else
#include <tt-metalium/circular_buffer.hpp>
#endif
#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/workload/legacy/tensor_accessor_args.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#else
#include <tt-metalium/tensor_accessor_args.hpp>
#endif

#include "amm_debug.hpp"
#include "amm_guard.hpp"
#include "amm_dram_audit.hpp"
#include "amm_hw.hpp"
#include "arg_tables.hpp"
#include "bands/bands_program.hpp"
#include "mm2d/mm2d_program.hpp"
#include "rows/rows_program.hpp"
#include "mode1d/mode1d_program.hpp"
#include "mlp/mlp_program.hpp"
#include "l1s/l1s_geometry.hpp"

namespace ttnn::experimental::prim::automatmul {

namespace {

// [a, w, output], or the fused MLP's [a, w_gu, w_down, hidden, output]; GCL4 (C8): output chunks 1.. at
// io_of_chunk(1).. (the slots up to kIoAfterChunks; the io indices after the chunks start there)
std::vector<uint32_t> io_addresses(const AutomatmulInputs& t, const Tensor& output) {
    auto ad = [](const Tensor& x) { return static_cast<uint32_t>(x.mesh_buffer().address()); };
    if (!t.outs.empty() || t.tern_a.has_value() || t.a2.has_value()) {
        // GCL4 (C8): output chunks at io_of_chunk(1..); GCL5 (C9): the addcmul's a / b at io kIoTern / + 1 (after the
        // bias, sparsity and chunk slots)
        TT_FATAL(!t.w2.has_value() && t.outs.size() < kMaxOutChunks, "automatmul: {} output chunks", t.outs.size() + 1);
        TT_FATAL(t.tern_a.has_value() == t.tern_b.has_value(), "automatmul: a fused addcmul needs a and b");
        std::vector<uint32_t> v{ad(t.a), ad(t.w), ad(output), t.bias.has_value() ? ad(*t.bias) : 0u,
                                t.sparsity.has_value() ? ad(*t.sparsity) : 0u};
        v.resize(kIoAfterChunks, 0u);
        for (size_t c = 0; c < t.outs.size(); ++c) {
            v[io_of_chunk(uint32_t(c + 1))] = ad(t.outs[c]);
        }
        if (t.tern_a.has_value()) {
            v.resize(kIoTern, 0u);
            v.push_back(ad(*t.tern_a));
            v.push_back(ad(*t.tern_b));
        }
        if (t.a2.has_value()) {  // GCL4 (two-tensor input): the activation's K suffix at io kIoKspl
            v.resize(kIoKspl, 0u);
            v.push_back(ad(*t.a2));
        }
        return v;
    }
    if (t.w2.has_value()) {
        TT_FATAL(t.hidden.has_value(), "automatmul: a fused MLP launch needs its hidden tensor");
        return {ad(t.a), ad(t.w), ad(*t.w2), ad(*t.hidden), ad(output)};
    }
    if (t.sparsity.has_value()) {  // NWT R1: io 4 (io 3 the bias slot, 0 without one)
        return {ad(t.a), ad(t.w), ad(output), t.bias.has_value() ? ad(*t.bias) : 0u, ad(*t.sparsity)};
    }
    if (t.bias.has_value()) {  // NAT: io 3
        return {ad(t.a), ad(t.w), ad(output), ad(*t.bias)};
    }
    return {ad(t.a), ad(t.w), ad(output)};
}

void patch(tt::tt_metal::Program& program, const LaunchSpec& spec, const std::vector<uint32_t>& addr) {
    for (const auto& s : spec.common_slots) {
        tt::tt_metal::GetCommonRuntimeArgs(program, s.kernel)[s.index] = addr[s.io] + s.offset;
    }
    for (const auto& s : spec.core_slots) {
        tt::tt_metal::GetRuntimeArgs(program, s.kernel, s.core)[s.index] = addr[s.io] + s.offset;
    }
}

// NAT-4 sub_device_id: a program built on a sub-device view of the weight (local cores (x, y), the view's NoC
// coordinates already the die's) runs on die cores (x + ox, y + oy): every kernel / CB / semaphore core range and
// per-core runtime-arg core, and the address slots' cores, move by the origin
tt::tt_metal::CoreRangeSet shift(const tt::tt_metal::CoreRangeSet& s, uint32_t ox, uint32_t oy) {
    std::vector<tt::tt_metal::CoreRange> rs;
    for (const auto& r : s.ranges()) {
        rs.emplace_back(tt::tt_metal::CoreCoord{r.start_coord.x + ox, r.start_coord.y + oy},
                        tt::tt_metal::CoreCoord{r.end_coord.x + ox, r.end_coord.y + oy});
    }
    return tt::tt_metal::CoreRangeSet(rs);
}

void to_sub_device(tt::tt_metal::ProgramDescriptor& pd, std::vector<bands::IoSlot>& io_slots, uint32_t ox, uint32_t oy) {
    for (auto& k : pd.kernels) {
        k.core_ranges = shift(k.core_ranges, ox, oy);
        for (auto& [c, v] : k.runtime_args) {
            c = tt::tt_metal::CoreCoord{c.x + ox, c.y + oy};
        }
    }
    for (auto& cb : pd.cbs) {
        cb.core_ranges = shift(cb.core_ranges, ox, oy);
    }
    for (auto& sm : pd.semaphores) {
        sm.core_ranges = shift(sm.core_ranges, ox, oy);
    }
    for (auto& sl : io_slots) {
        sl.core = Core{sl.core.first + ox, sl.core.second + oy};
    }
}

}  // namespace

AutomatmulSpecProgramFactory::cached_program_t AutomatmulSpecProgramFactory::create(
    const AutomatmulParams& operation_attributes, const AutomatmulInputs& tensor_args, Tensor& output) {
    // USE (DESIGN §2.40): a program-cache miss inside a trace capture cannot run (tt-metal refuses its binaries)
    argtab::refuse_in_capture(tensor_args.a.device(), "a new program");
    const LaunchSpec& spec = *operation_attributes.spec;
    // Kernel handles are the descriptor's kernel indices (Program(ProgramDescriptor) creates them in order).
    tt::tt_metal::Program program{spec.program};
    for (const auto& s : spec.common_slots) {
        TT_FATAL(
            s.index < tt::tt_metal::GetCommonRuntimeArgs(program, s.kernel).size(),
            "automatmul: common slot {} out of range for kernel {}",
            s.index,
            s.kernel);
    }
    patch(program, spec, io_addresses(tensor_args, output));
    return cached_program_t{std::move(program), shared_variables_t{}};
}

void AutomatmulSpecProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const AutomatmulParams& operation_attributes,
    const AutomatmulInputs& tensor_args,
    Tensor& output) {
    patch(cached_program.program, *operation_attributes.spec, io_addresses(tensor_args, output));
}

AutomatmulMeshSpecFactory::cached_mesh_workload_t AutomatmulMeshSpecFactory::create_mesh_workload(
    const AutomatmulParams& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/,
    const AutomatmulInputs& tensor_args,
    Tensor& output) {
    argtab::refuse_in_capture(tensor_args.a.device(), "a new program");  // USE (DESIGN §2.40)
    const auto& ms = *operation_attributes.mesh_spec;
    const auto addr = io_addresses(tensor_args, output);
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> sv;
    for (uint32_t i = 0; i < ms.programs.size(); ++i) {
        const auto& [range, spec] = ms.programs[i];
        tt::tt_metal::Program program{spec->program};
        patch(program, *spec, addr);
        workload.add_program(range, std::move(program));
        sv[range] = shared_variables_t{i};
    }
    return cached_mesh_workload_t{std::move(workload), std::move(sv)};
}

void AutomatmulMeshSpecFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const AutomatmulParams& operation_attributes,
    const AutomatmulInputs& tensor_args,
    Tensor& output) {
    const auto& ms = *operation_attributes.mesh_spec;
    const auto addr = io_addresses(tensor_args, output);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        const auto& spec = *ms.programs.at(cached_workload.shared_variables.at(range).index).second;
        patch(program, spec, addr);
    }
}

NativeDescriptor native_descriptor(const NativeLaunch& L, const AutomatmulInputs& tensor_args, const Tensor& output) {
    const Tensor& a = tensor_args.a;
    CallIo io;
    const auto& shape = a.logical_shape();
    io.M = shape[shape.rank() - (L.epi.tra ? 1 : 2)];  // (NAT-4: transpose_a's input is [K, M])
    io.in_tile_h = a.tensor_spec().tile().get_height();
    io.in_l1 = a.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    io.out_l1 = output.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    io.in_sharded = a.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    io.out_sharded = output.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    const auto addr = io_addresses(tensor_args, output);
    io.a_addr = addr[0];
    io.a_pstride = a.buffer() != nullptr ? uint32_t(a.buffer()->aligned_page_size()) : 0u;  // NAT-4
    io.w_addr = addr[1];
    io.out_addr = tensor_args.w2.has_value() ? addr.back() : addr[2];
    if (tensor_args.bias.has_value()) {
        io.bias_addr = addr[3];
        io.bias_accessor_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.bias->buffer()).get_compile_time_args();
    }
    if (tensor_args.sparsity.has_value()) {  // NWT R1
        io.sp_addr = addr[4];
        io.sp_accessor_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.sparsity->buffer()).get_compile_time_args();
    }
    if (tensor_args.tern_a.has_value()) {  // GCL5 (C9)
        io.ta_io = kIoTern;
        io.ta_addr = addr[kIoTern];
        io.tb_addr = addr[kIoTern + 1];
        io.ta_accessor_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.tern_a->buffer()).get_compile_time_args();
        io.tb_accessor_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.tern_b->buffer()).get_compile_time_args();
    }
    if (tensor_args.a2.has_value()) {  // GCL4 (two-tensor input): the K suffix, any placement, the prefix's dtype
        const auto& m1 = a.memory_config();
        const auto& m2 = tensor_args.a2->memory_config();
        TT_FATAL(L.epi.kspl != 0 && tensor_args.a2->dtype() == a.dtype(),
                 "automatmul: a two-tensor input needs both tensors in one dtype");
        io.a2_addr = addr[kIoKspl];
        io.a2_accessor_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.a2->buffer()).get_compile_time_args();
        // both interleaved in one buffer type: the bank walk; else both through their accessors
        io.kspl_acc = m1.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
                      m2.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
                      m1.buffer_type() != m2.buffer_type();
    }
    // as ttnn.TensorAccessorArgs(tensor) does (the device buffer, not the mesh buffer): the same compile-time args as
    // the Python builders'
    io.a_accessor_ct = tt::tt_metal::TensorAccessorArgs(*a.buffer()).get_compile_time_args();
    io.out_accessor_ct = tt::tt_metal::TensorAccessorArgs(*output.buffer()).get_compile_time_args();
    if (output.layout() == tt::tt_metal::Layout::ROW_MAJOR) {  // NAT12b
        io.out_n = output.logical_shape()[-1];
        io.out_rowb = uint32_t(output.buffer()->aligned_page_size());
    }
    io.cb_room = L.cb_room;
    io.kernel_dir = L.kernel_dir;
    io.w_buffer = tensor_args.w.buffer();  // NWT-3 (the in-place in1 CB)
    io.fabric = L.fabric;  // FAB
    tt::tt_metal::ProgramDescriptor pd;
    std::vector<bands::IoSlot> io_slots;
    if (const auto* bc = std::get_if<AutomatmulBandsProgramConfig>(&L.config)) {
        auto bp = bands::build_bands_program(*L.weight, L.epi, io, *bc);
        pd = std::move(bp.program);
        io_slots = std::move(bp.io_slots);
    } else if (const auto* gc = std::get_if<AutomatmulGatherProgramConfig>(&L.config)) {
        const auto& w = *L.weight;
        const uint32_t th = gc->bands.tile_h;
        const uint32_t Mt = (io.M + th - 1) / th;
        const uint32_t out_Nt = hw::is_pair(L.epi.act) ? w.Nt / 2 : w.Nt;
        bands::GatherIo gio;
        gio.ig = l1s::shard_geom(a.memory_config(), Mt, w.Kt, th);
        gio.og = l1s::shard_geom(output.memory_config(), Mt, out_Nt, th);
        gio.s_force = gc->s_force;
        // the sharded side is addressed through the shard tables: an interleaved stand-in accessor (as _l1s._acc_args)
        auto stand_in = [](const Tensor& t) {
            return t.memory_config().buffer_type() == tt::tt_metal::BufferType::L1
                       ? tt::tt_metal::TensorAccessorArgs::create_l1_interleaved().get_compile_time_args()
                       : tt::tt_metal::TensorAccessorArgs::create_dram_interleaved().get_compile_time_args();
        };
        if (gio.ig.has_value()) {
            io.a_accessor_ct = stand_in(a);
        }
        if (gio.og.has_value()) {
            io.out_accessor_ct = stand_in(output);
        }
        auto bp = bands::build_bands_program(w, L.epi, io, gc->bands, &gio);
        pd = std::move(bp.program);
        io_slots = std::move(bp.io_slots);
    } else if (const auto* mc = std::get_if<AutomatmulMlpProgramConfig>(&L.config)) {
        TT_FATAL(L.weight2 && tensor_args.hidden.has_value(), "automatmul: fused MLP without its down weight / hidden");
        const Tensor& hid = *tensor_args.hidden;
        const auto hid_ct = tt::tt_metal::TensorAccessorArgs(*hid.buffer()).get_compile_time_args();
        CallIo ia = io, ib = io;  // x -> hidden (gate | up, SwiGLU), hidden -> y (down)
        ia.out_l1 = true;
        ia.out_addr = addr[3];
        ia.out_accessor_ct = hid_ct;
        ib.in_l1 = true;
        ib.a_addr = addr[3];
        ib.w_addr = addr[2];
        ib.out_addr = addr[4];
        ib.a_accessor_ct = hid_ct;
        auto mp = mlp::build_fused_mlp_program(*L.weight, *L.weight2, ia, ib, *mc);
        pd = std::move(mp.program);
        io_slots = std::move(mp.io_slots);
    } else if (const auto* c1 = std::get_if<Automatmul1DProgramConfig>(&L.config)) {
        const auto w_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.w.buffer()).get_compile_time_args();
        auto mp = mode1d::build_1d_program(*L.weight, L.epi, io, w_ct, *c1);
        pd = std::move(mp.program);
        io_slots = std::move(mp.io_slots);
    } else if (const auto* rc = std::get_if<AutomatmulRowsProgramConfig>(&L.config)) {
        auto rp = rows::build_rows_program(*L.weight, L.epi, io, *rc);
        pd = std::move(rp.program);
        io_slots = std::move(rp.io_slots);
    } else {
        const auto& ch = std::get<Automatmul2DChunk>(L.config);
        const auto w_ct = tt::tt_metal::TensorAccessorArgs(*tensor_args.w.buffer()).get_compile_time_args();
        auto mp = mm2d::build_mm2d_program(*L.weight, L.epi, io, w_ct, ch);
        pd = std::move(mp.program);
        io_slots = std::move(mp.io_slots);
    }
    if (L.fabric) {  // FAB (DESIGN.md 2.41 item 4): AMM_RD1 on every NoC1 kernel
        guard::dram::apply_fabric_bit(pd);
    }
    return NativeDescriptor{std::move(pd), std::move(io_slots)};
}

NativeCachedProgram native_create(
    const AutomatmulParams& operation_attributes, const AutomatmulInputs& tensor_args, Tensor& output) {
    const NativeLaunch& L = *operation_attributes.native;
    const Tensor& a = tensor_args.a;
    // USE (DESIGN §2.40): only a ttnn program-cache miss gets here; inside a trace capture tt-metal refuses the new
    // program's binaries (and our table write) anyway: say so in automatmul's words, before anything is built
    argtab::refuse_in_capture(a.device(), "a new program");
    const auto addr = io_addresses(tensor_args, output);
    auto [pd, io_slots] = native_descriptor(L, tensor_args, output);
    guard::check_program(pd, *L.weight);  // GRD: K5 / K6 / K7 before launch on every die (DESIGN.md §1.2 K6, 2.50)
    // KRN: DRAM doors, the response-VC lock and the posted writes' fence before launch (DESIGN.md 2.41); a program is
    // built once per call signature, so the check never runs on a cached call
    // FAB (DESIGN.md 2.41 item 4): the real fabric bit (under it the routers' acked NoC1 DRAM writes count: every NoC1
    // DRAM read must be <= 1 KiB), the door rules under both door tables (the die's is one of them)
    if (debug::get_or("DRAMCHK", "1") != "0") {  // HANG2 (DESIGN.md 2.108): hook DRAMCHK=0, hang A / B only
        guard::dram::check_program_all_tables(pd, "program", L.fabric);
    }
    if (L.weight->ox || L.weight->oy) {  // NAT-4: built on a sub-device view (local cores): to the die's cores
        to_sub_device(pd, io_slots, L.weight->ox, L.weight->oy);
    }
    // GCL4 (C8 fix, QB2 291947): the output chunks' slots (io >= kIoChunk1) hold their chunk's address + offset before
    // the conversion, which derives each fixup's offset from the arg's value (value - addr[io]). mm2d writes the output's
    // address there (it knows only the output's): the conversion then kept chunk 0's address in every chunk's slot, so
    // every core wrote chunk 0 (wrong data, ARGTAB on). Other slots are written with their own address already
    for (const auto& s : io_slots) {
        if (s.io < kIoChunk1 || s.io >= kIoAfterChunks) {  // (the chunk slots only; GCL5's addcmul a / b are written right)
            continue;
        }
        TT_FATAL(s.io < addr.size() && s.kernel < pd.kernels.size(), "automatmul: io slot {} without an address", s.io);
        for (auto& [c, v] : pd.kernels[s.kernel].runtime_args) {
            if (c.x == s.core.first && c.y == s.core.second && s.index < v.size()) {
                v[s.index] = addr[s.io] + s.offset;
            }
        }
    }
    NativeShared sv;
    if (L.arg_tables) {
        // the weights' address args are found by value (as _dispatch.Launcher does: weights=((1, extent), ...))
        std::vector<std::pair<uint32_t, uint32_t>> weights{
            {1u, L.weight->batch * L.weight->Kt * L.weight->Nt * L.weight->tb}};  // (NAT: every batch)
        if (L.weight2) {
            weights.emplace_back(2u, L.weight2->Kt * L.weight2->Nt * L.weight2->tb);
        }
        std::vector<argtab::AddrSlot> slots;
        for (const auto& s : io_slots) {
            if (s.io != 1 && !(L.weight2 && s.io == 2)) {
                slots.push_back(argtab::AddrSlot{s.kernel, s.core, s.index, s.io});
            }
        }
        auto& store = argtab::Store::of(a.device());
        auto conv = argtab::convert(
            pd, slots, addr, weights, [&](const argtab::Rows& r) { return store.place(r); },
            L.kernel_dir + "/amm_args.h");
        sv.common_slots = std::move(conv.common_slots);
        sv.core_slots = std::move(conv.core_slots);
    } else {
        for (const auto& s : io_slots) {
            sv.core_slots.push_back(CoreSlot{
                .kernel = s.kernel, .core = tt::tt_metal::CoreCoord{s.core.first, s.core.second}, .index = s.index,
                .io = s.io, .offset = s.offset});
        }
    }
    for (const auto& c : pd.cbs) {
        sv.w_cb = sv.w_cb || c.buffer != nullptr;
    }
    tt::tt_metal::Program program{pd};
    return NativeCachedProgram{std::move(program), std::move(sv)};
}

void native_override(NativeCachedProgram& cached_program, const AutomatmulInputs& tensor_args, Tensor& output) {
    const auto addr = io_addresses(tensor_args, output);
    auto& sv = cached_program.shared_variables;
    for (const auto& s : sv.common_slots) {
        tt::tt_metal::GetCommonRuntimeArgs(cached_program.program, s.kernel)[s.index] = addr[s.io] + s.offset;
    }
    for (const auto& s : sv.core_slots) {
        tt::tt_metal::GetRuntimeArgs(cached_program.program, s.kernel, s.core)[s.index] = addr[s.io] + s.offset;
    }
    if (sv.w_cb) {  // NWT-3: the in-place in1 CB sits on this call's weight shards
        for (const auto& c : cached_program.program.circular_buffers()) {
            if (c->globally_allocated()) {
                tt::tt_metal::UpdateDynamicCircularBufferAddress(cached_program.program, c->id(), *tensor_args.w.buffer());
            }
        }
    }
}

}  // namespace ttnn::experimental::prim::automatmul
