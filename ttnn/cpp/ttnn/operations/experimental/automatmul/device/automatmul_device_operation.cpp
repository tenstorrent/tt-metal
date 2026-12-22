// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "automatmul_device_operation.hpp"
#include "amm_debug.hpp"
#include "arg_tables.hpp"

#include <functional>

#include <tt_stl/assert.hpp>

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim::automatmul {

namespace {

void combine(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

}  // namespace

LaunchSpec::LaunchSpec(
    tt::tt_metal::ProgramDescriptor program_, std::vector<CommonSlot> common_slots_, std::vector<CoreSlot> core_slots_) :
    program(std::move(program_)), common_slots(std::move(common_slots_)), core_slots(std::move(core_slots_)) {
    TT_FATAL(!program.kernels.empty(), "automatmul: a LaunchSpec needs at least one kernel");
    for (const auto& s : common_slots) {
        TT_FATAL(s.kernel < program.kernels.size(), "automatmul: common slot kernel {} out of range", s.kernel);
        TT_FATAL(
            s.index < program.kernels[s.kernel].common_runtime_args.size(),
            "automatmul: common slot index {} out of range",
            s.index);
        TT_FATAL(s.io < kNumIo, "automatmul: io index {} out of range", s.io);
    }
    for (const auto& s : core_slots) {
        TT_FATAL(s.kernel < program.kernels.size(), "automatmul: core slot kernel {} out of range", s.kernel);
        TT_FATAL(s.io < kNumIo, "automatmul: io index {} out of range", s.io);
    }
    // Structural hash (ignoring a custom hash the Python launcher may have memoized on the descriptor) ...
    auto structural = program;
    structural.custom_program_hash.reset();
    uint64_t h = std::hash<tt::tt_metal::ProgramDescriptor>{}(structural);
    // ... plus every runtime-arg value but the io slots (a hit patches only those).
    std::vector<std::vector<bool>> is_common_slot(program.kernels.size());
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        is_common_slot[k].assign(program.kernels[k].common_runtime_args.size(), false);
    }
    for (const auto& s : common_slots) {
        is_common_slot[s.kernel][s.index] = true;
    }
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        const auto& kd = program.kernels[k];
        combine(h, kd.common_runtime_args.size());
        for (size_t i = 0; i < kd.common_runtime_args.size(); ++i) {
            combine(h, is_common_slot[k][i] ? 0xA11CE5ULL : kd.common_runtime_args[i]);
        }
        combine(h, kd.runtime_args.size());
        for (const auto& [core, args] : kd.runtime_args) {
            combine(h, (uint64_t(core.x) << 32) | core.y);
            combine(h, args.size());
            for (size_t i = 0; i < args.size(); ++i) {
                bool slot = false;
                for (const auto& s : core_slots) {
                    if (s.kernel == k && s.core == core && s.index == i) {
                        slot = true;
                        break;
                    }
                }
                combine(h, slot ? 0xA11CE5ULL : args[i]);
            }
        }
    }
    combine(h, common_slots.size());
    for (const auto& s : common_slots) {
        combine(h, (uint64_t(s.kernel) << 40) | (uint64_t(s.index) << 8) | s.io);
        combine(h, s.offset);
    }
    combine(h, core_slots.size());
    for (const auto& s : core_slots) {
        combine(h, (uint64_t(s.kernel) << 40) | (uint64_t(s.index) << 8) | s.io);
        combine(h, (uint64_t(s.core.x) << 32) | s.core.y);
        combine(h, s.offset);
    }
    hash = h;
}

uint64_t WeightLayout::content_hash() const {
    if (cached_hash_) {
        return cached_hash_;
    }
    uint64_t h = 0x5EED;
    for (uint64_t v : {uint64_t(K), uint64_t(N), uint64_t(Kt), uint64_t(Nt), uint64_t(wdtype), uint64_t(fidelity),
                       uint64_t(tb), uint64_t(pairs), uint64_t(n_half), uint64_t(out_perm), uint64_t(kt8), uint64_t(kr),
                       uint64_t(gx), uint64_t(gy), uint64_t(dst_fp32), uint64_t(il), uint64_t(trb), uint64_t(batch),
                       uint64_t(bpb), uint64_t(l1_banks), uint64_t(l1_shr), uint64_t(l1_shc), uint64_t(ox), uint64_t(oy),
                       uint64_t(subdev), uint64_t(ttr), uint64_t(l1_bps), uint64_t(dsh)}) {
        combine(h, v);
    }
    if (tw != 32) {  // NAT8: a 32x16-tile weight (32: the hash as before)
        combine(h, 0x7716000000000000ULL | tw);
    }
    for (const auto& [x, y] : l1_shard_cores) {  // NWT-3: the in-place batched program runs on the shard cores
        combine(h, (uint64_t(x) << 32) | y);
    }
    for (const auto& [c, v] : co) {
        combine(h, (uint64_t(c.first) << 32) | c.second);
        for (auto x : v) {
            combine(h, x);
        }
    }
    for (int x : phys_x) {  // HRV2: the column model (die_phys_x, a diagnostic, is not hashed)
        combine(h, uint64_t(x));
    }
    for (const auto& r : readers) {
        for (auto x : r) {
            combine(h, x);
        }
    }
    for (int32_t r : bank_row) {  // HRV2: the die's bank rows (ILNOC1's pair on a sub-device view)
        combine(h, uint64_t(int64_t(r)));
    }
    for (const auto& s : strips) {
        for (uint64_t x : {s.bank, s.j, s.w, s.c0, s.off_tiles, s.row_stride}) {
            combine(h, x);
        }
    }
    cached_hash_ = h ? h : 1;
    return cached_hash_;
}

AutomatmulDeviceOperation::program_factory_t AutomatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    if (attrs.native.has_value()) {
        if (std::holds_alternative<Automatmul2DChunk>(attrs.native->config)) {
            return Automatmul2DProgramFactory{};
        }
        if (std::holds_alternative<AutomatmulRowsProgramConfig>(attrs.native->config)) {
            return AutomatmulRowsProgramFactory{};
        }
        if (std::holds_alternative<AutomatmulGatherProgramConfig>(attrs.native->config)) {
            return AutomatmulGatherProgramFactory{};
        }
        if (std::holds_alternative<Automatmul1DProgramConfig>(attrs.native->config)) {
            return Automatmul1DProgramFactory{};
        }
        if (std::holds_alternative<AutomatmulMlpProgramConfig>(attrs.native->config)) {
            return AutomatmulMlpProgramFactory{};
        }
        return AutomatmulBandsProgramFactory{};
    }
    if (attrs.mesh_spec != nullptr) {
        return AutomatmulMeshSpecFactory{};
    }
    return AutomatmulSpecProgramFactory{};
}

void AutomatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(
        attrs.spec != nullptr || attrs.mesh_spec != nullptr || attrs.native.has_value(), "automatmul: nothing to launch");
    TT_FATAL(t.a.is_allocated() && t.w.is_allocated() && t.output.is_allocated(), "automatmul: unallocated io tensor");
    TT_FATAL(t.a.device() == t.w.device() && t.a.device() == t.output.device(), "automatmul: io on different devices");
}

void AutomatmulDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

AutomatmulDeviceOperation::spec_return_value_t AutomatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.output.tensor_spec();
}

AutomatmulDeviceOperation::tensor_return_value_t AutomatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& t) {
    return t.output;
}

ttsl::hash::hash_t AutomatmulDeviceOperation::compute_program_hash(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return attrs.hash;
}

MeshLaunchSpec::MeshLaunchSpec(
    std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<const LaunchSpec>>> p) :
    programs(std::move(p)) {
    TT_FATAL(!programs.empty(), "automatmul: a MeshLaunchSpec needs at least one program");
    uint64_t h = 0x3E5;
    for (const auto& [range, spec] : programs) {
        combine(h, std::hash<ttnn::MeshCoordinateRange>{}(range));
        combine(h, spec->hash);
    }
    hash = h;
}

uint64_t native_launch_hash(const NativeLaunch& L, const AutomatmulInputs& t) {
    uint64_t h = L.weight_hash;
    combine(h, L.config.index());
    const AutomatmulBandsProgramConfig* c = std::get_if<AutomatmulBandsProgramConfig>(&L.config);
    if (const auto* mc = std::get_if<AutomatmulMlpProgramConfig>(&L.config)) {
        combine(h, L.weight2_hash);
        for (const auto* p : {&mc->phase_a, &mc->phase_b}) {
            for (uint64_t v : {uint64_t(p->P), uint64_t(p->cs), uint64_t(p->ks), uint64_t(p->tile_h), uint64_t(p->swap),
                               uint64_t(p->act), uint64_t(p->compact), uint64_t(p->l1b_kb.value_or(0))}) {
                combine(h, v);
            }
        }
        combine(h, mc->room_a);
        combine(h, mc->room_b);
    }
    if (const auto* gc = std::get_if<AutomatmulGatherProgramConfig>(&L.config)) {
        c = &gc->bands;
        combine(h, gc->s_force.value_or(0));
        combine(h, gc->s_force.has_value());
    }
    if (c != nullptr) {
        for (uint64_t v : {uint64_t(c->P), uint64_t(c->cs), uint64_t(c->ks), uint64_t(c->tile_h), uint64_t(c->swap),
                           uint64_t(c->act), uint64_t(c->compact), uint64_t(c->l1b_kb.value_or(0))}) {
            combine(h, v);
        }
    } else if (std::holds_alternative<AutomatmulMlpProgramConfig>(L.config)) {
        // (hashed above)
    } else if (const auto* c1 = std::get_if<Automatmul1DProgramConfig>(&L.config)) {
        for (uint64_t v : {uint64_t(c1->Mt), uint64_t(c1->pcn), uint64_t(c1->ibw), uint64_t(c1->sub_h),
                           uint64_t(c1->sub_w), uint64_t(c1->nslot0), uint64_t(c1->nslot1), uint64_t(c1->in0_amm),
                           uint64_t(c1->corner), uint64_t(c1->place), uint64_t(int64_t(c1->east_anchor)),
                           uint64_t(c1->geo_gx), uint64_t(c1->geo_gy), uint64_t(c1->w_interleaved),
                           uint64_t(c1->fence_early), uint64_t(c1->ded)}) {
            combine(h, v);
        }
        for (int x : c1->phys_x) {
            combine(h, uint64_t(int64_t(x)));
        }
        if (c1->pk) {  // PK (DESIGN.md 2.103): only when set, so every other program's hash stays as it was
            combine(h, 0x504bu);
            combine(h, c1->pk);
        }
    } else if (const auto* rc = std::get_if<AutomatmulRowsProgramConfig>(&L.config)) {
        combine(h, rc->act_ra);
        combine(h, rc->wdist_ra);
    } else {
        const auto& k = std::get<Automatmul2DChunk>(L.config);
        for (uint64_t v : {uint64_t(k.Mt), uint64_t(k.Nt), uint64_t(k.mt0), uint64_t(k.nt0), uint64_t(k.ibw),
                           uint64_t(k.sub_h), uint64_t(k.sub_w), uint64_t(k.rem), uint64_t(k.pcm), uint64_t(k.pcn),
                           uint64_t(k.l1acc), uint64_t(k.read_ahead), uint64_t(k.cb_budget), uint64_t(k.in0_amm),
                           uint64_t(k.tr), uint64_t(k.nob), uint64_t(k.nobw), uint64_t(k.bq), uint64_t(k.bg),
                           uint64_t(k.bl1)}) {
            combine(h, v);
        }
        if (k.sparse.has_value()) {  // NWT R1
            const auto& sp = *k.sparse;
            for (uint64_t v : {uint64_t(0x5BA25E), uint64_t(sp.T), uint64_t(sp.E), uint64_t(sp.D0), uint64_t(sp.pages),
                               uint64_t(sp.page_bytes), uint64_t(sp.k), uint64_t(sp.a_sparse), uint64_t(sp.zero_fill),
                               uint64_t(sp.cap), uint64_t(sp.res), uint64_t(sp.in1_slots), uint64_t(sp.mc)}) {
                combine(h, v);
            }
        }
        if (k.natw) {  // R2D: only when set, so every other program's hash stays as it was
            combine(h, 0x6e617477ULL);
        }
        if (k.hb0) {  // NAT29: block 0 in two half-depth parts (only when set: every other hash as it was)
            combine(h, 0x686230ULL);
        }
    }
    for (uint64_t v : {uint64_t(L.cb_room.value_or(0)), uint64_t(L.cb_room.has_value()), uint64_t(L.epi.odt),
                       uint64_t(L.epi.idt), uint64_t(L.epi.bias), uint64_t(L.epi.bdt), uint64_t(L.arg_tables),
                       uint64_t(L.epi.tra)}) {
        combine(h, v);
    }
    if (L.epi.rm) {  // NAT12b: only when set, so every other program's hash stays as it was
        combine(h, 0x726d6f7574ULL);
    }
    if (L.epi.ochunk) {  // GCL4 (C8): only when set (every other program's hash stays as it was)
        combine(h, 0xC8C8ULL + L.epi.ochunk);
        combine(h, uint64_t(t.outs.size()));
    }
    // FAB (DESIGN.md 2.41 item 4): a program built without the fabric bit is never reused with it (and back); off adds
    // nothing, so the default key is unchanged
    if (L.fabric) {
        combine(h, 0xFAB1ULL);
    }
    // NAT5: in0_column_offset's window (none adds nothing: the default key is unchanged)
    if (L.epi.ktf) {
        combine(h, (uint64_t(L.epi.koff) << 32) | L.epi.ktf);
    }
    if (L.epi.act.has_value()) {
        combine(h, std::hash<std::string>{}(L.epi.act->op));
        combine(h, L.epi.act->p0);
        combine(h, L.epi.act->p1);
        combine(h, L.epi.act->p2);
    }
    combine(h, std::hash<std::string>{}(L.kernel_dir));
    combine(
        h,
        ttsl::hash::hash_objects_with_default_seed(
            t.a.logical_shape(), t.a.dtype(), t.a.tensor_spec().tile(), t.a.memory_config(), t.output.memory_config(),
            t.output.dtype(), t.output.tensor_spec().tile()));
    // the weight tensor's spec: a raw weight is read in place through its TensorAccessor, whose compile-time args depend
    // on its shard spec (an L1-sharded weight's grid); a freed weight's address reused by another spec must not hit
    combine(h, ttsl::hash::hash_objects_with_default_seed(t.w.logical_shape(), t.w.dtype(), t.w.tensor_spec().tile(),
                                                         t.w.memory_config()));
    if (t.w2.has_value()) {
        combine(h, ttsl::hash::hash_objects_with_default_seed(t.w2->logical_shape(), t.w2->dtype(),
                                                             t.w2->tensor_spec().tile(), t.w2->memory_config()));
    }
    if (t.bias.has_value()) {  // NAT: the bias accessor's compile-time args depend on its spec
        combine(h, ttsl::hash::hash_objects_with_default_seed(t.bias->logical_shape(), t.bias->dtype(),
                                                               t.bias->tensor_spec().tile(), t.bias->memory_config()));
    }
    if (t.sparsity.has_value()) {  // NWT R1: the mask / index accessor's compile-time args depend on its spec
        combine(h, ttsl::hash::hash_objects_with_default_seed(t.sparsity->logical_shape(), t.sparsity->dtype(),
                                                               t.sparsity->memory_config()));
    }
    // GCL5 (C9): the fused addcmul (only when set: every other program's key stays as it was): its form, scalar and
    // the operands' specs (their accessors' compile-time args)
    if (L.epi.tern) {
        combine(h, 0xC9C9ULL + (uint64_t(L.epi.tern_brow) << 8) + (uint64_t(L.epi.tadt) << 16) +
                       (uint64_t(L.epi.tbdt) << 24) + (uint64_t(L.epi.tern_sc) << 32));
        for (const auto* x : {&t.tern_a, &t.tern_b}) {
            if (x->has_value()) {
                combine(h, ttsl::hash::hash_objects_with_default_seed((*x)->logical_shape(), (*x)->dtype(),
                                                                       (*x)->tensor_spec().tile(),
                                                                       (*x)->memory_config()));
            }
        }
    }
    // GCL4 (two-tensor input): the K split and the suffix's spec (only when set: every other program's key stays)
    if (L.epi.kspl) {
        combine(h, 0x6B5B1ULL + (uint64_t(L.epi.kspl) << 20));
        if (t.a2.has_value()) {
            combine(h, ttsl::hash::hash_objects_with_default_seed(t.a2->logical_shape(), t.a2->dtype(),
                                                                   t.a2->tensor_spec().tile(), t.a2->memory_config()));
        }
    }
    // the debug hooks (IN0_PFWAIT, 1D_ILNOC1, ...) change the built program (defines, kernels) but not the launch: a
    // forced call must not hit the unforced call's cached program (job 272221: _debug.force(IN0_PFWAIT) in one process
    // reran A's program). An empty table adds nothing, so the default key is unchanged.
    if (const std::string dk = debug::key(); !dk.empty()) {
        combine(h, std::hash<std::string>{}(dk));
    }
    // USE (DESIGN §2.40): after automatmul.release() the old table addresses are gone: no program built before it may
    // hit (0 until the first release, so the default key is unchanged)
    if (L.arg_tables) {
        if (const uint64_t ep = argtab::release_epoch(); ep != 0) {
            combine(h, 0x5E1EA5EULL + ep);
        }
    }
    return h;
}

}  // namespace ttnn::experimental::prim::automatmul

namespace ttnn::prim {

Tensor automatmul_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::LaunchSpec& spec,
    const std::vector<Tensor>& outs,
    const std::optional<Tensor>& tern_a,
    const std::optional<Tensor>& tern_b) {
    using Op = ttnn::experimental::prim::automatmul::AutomatmulDeviceOperation;
    Op::tensor_args_t args{a, w, output};
    args.outs = outs;
    args.tern_a = tern_a;  // GCL5 (C9)
    args.tern_b = tern_b;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.spec = &spec, .mesh_spec = nullptr, .native = std::nullopt, .hash = spec.hash},
        args);
}

Tensor automatmul_native_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::NativeLaunch& launch,
    const std::optional<Tensor>& w2,
    const std::optional<Tensor>& hidden,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& sparsity,
    const std::vector<Tensor>& outs,
    const std::optional<Tensor>& tern_a,
    const std::optional<Tensor>& tern_b,
    const std::optional<Tensor>& a2) {
    using Op = ttnn::experimental::prim::automatmul::AutomatmulDeviceOperation;
    TT_FATAL(a2.has_value() == (launch.epi.kspl != 0), "automatmul: a two-tensor input needs its K suffix and kspl");
    Op::tensor_args_t args{a, w, output, w2, hidden, bias, sparsity, outs, tern_a, tern_b, a2};
    Op::operation_attributes_t attrs{
        .spec = nullptr,
        .mesh_spec = nullptr,
        .native = launch,
        .hash = ttnn::experimental::prim::automatmul::native_launch_hash(launch, args)};
    return ttnn::device_operation::launch<Op>(attrs, args);
}

Tensor automatmul_mesh_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::MeshLaunchSpec& spec,
    const std::vector<Tensor>& outs,
    const std::optional<Tensor>& tern_a,
    const std::optional<Tensor>& tern_b) {
    using Op = ttnn::experimental::prim::automatmul::AutomatmulDeviceOperation;
    Op::tensor_args_t args{a, w, output};
    args.outs = outs;
    args.tern_a = tern_a;  // GCL5 (C9)
    args.tern_b = tern_b;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{.spec = nullptr, .mesh_spec = &spec, .native = std::nullopt, .hash = spec.hash},
        args);
}

}  // namespace ttnn::prim
