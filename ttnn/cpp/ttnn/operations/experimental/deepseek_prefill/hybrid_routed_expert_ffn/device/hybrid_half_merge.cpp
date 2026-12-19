// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "hybrid_half_merge.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include "kernels/hybrid_rt_table.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/moe_fused_swiglu/device/moe_fused_swiglu_geometry.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::hybrid_routed_expert_ffn {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::ProgramDescriptor;
using tt::tt_metal::SemaphoreDescriptor;

// Both halves' semaphores live in ONE id space and the two passes reuse it.
//
// They can, because the passes are strictly ordered: the first is finished everywhere before the
// second begins anywhere, so no id is ever live for both. The pass barrier is what makes that true,
// and it also has to zero the shared ids -- the first pass leaves them at arbitrary values and the
// second's waits assume they start at zero.
//
// The barrier's own semaphore is therefore the one id that must NOT be reused, so it sits above
// both halves' blocks and is never reset.
uint32_t merge_semaphores(const ProgramDescriptor& fused, const ProgramDescriptor& unified, ProgramDescriptor& out) {
    std::map<uint32_t, SemaphoreDescriptor> by_id;
    for (const auto* half : {&fused, &unified}) {
        for (const auto& sem : half->semaphores) {
            auto [it, inserted] = by_id.emplace(sem.id, sem);
            if (!inserted) {
                // Sharing an id is the design; sharing it with a different shape is not, and the
                // program would silently keep whichever half was emitted first.
                TT_FATAL(
                    it->second.core_ranges == sem.core_ranges && it->second.core_type == sem.core_type &&
                        it->second.initial_value == sem.initial_value,
                    "the two halves disagree on semaphore {}: one id cannot carry two configurations",
                    sem.id);
            }
        }
    }
    TT_FATAL(!by_id.empty(), "neither half declared a semaphore; the pass barrier has nothing to model itself on");

    const uint32_t barrier_id = by_id.rbegin()->first + 1;
    TT_FATAL(
        barrier_id <
            ::ttnn::operations::experimental::deepseek_prefill::moe_fused_swiglu::geometry::NUM_DEVICE_SEMAPHORES,
        "the merged program needs {} semaphores (both halves' shared block plus the pass barrier) but a core has "
        "{}; the halves' blocks are {} and {} ids wide",
        barrier_id + 1,
        ::ttnn::operations::experimental::deepseek_prefill::moe_fused_swiglu::geometry::NUM_DEVICE_SEMAPHORES,
        fused.semaphores.size(),
        unified.semaphores.size());

    SemaphoreDescriptor barrier = by_id.begin()->second;
    barrier.id = barrier_id;
    barrier.initial_value = 0;

    for (const auto& [id, sem] : by_id) {
        out.semaphores.push_back(sem);
    }
    out.semaphores.push_back(barrier);
    return barrier_id;
}

// Lays both halves' circular buffers over one L1 arena.
//
// Each half keeps its own descriptors, page sizes and formats untouched and is laid out from the
// arena's base, so the two overlap exactly. The alternative -- folding both halves' indices into
// shared alias groups -- would force every group's total to a multiple of every member's page
// size, and a bf8 tile (1088 B) against a bf16 one (2048 B) gives a 34816 B granule.
//
// Returns the arena bytes a core needs: the larger half, not the sum.
uint32_t overlay_circular_buffers(
    ProgramDescriptor& fused,
    ProgramDescriptor& unified,
    bool run_fused_pass,
    tt::tt_metal::Buffer* l1_arena,
    uint32_t alignment,
    ProgramDescriptor& out) {
    // Fused pass off: its buffers are never touched, so they are not placed and no arena is needed.
    // Every remaining CB is the unified half's and is allocated the ordinary way.
    if (!run_fused_pass) {
        for (auto& cb : unified.cbs) {
            out.cbs.push_back(cb);
        }
        return 0;
    }

    // What one core actually owns in the arena. Every placed byte is checked against it: the
    // offsets below are computed here, while the arena is sized independently by the caller, and
    // nothing else compares the two. Overrunning it would walk into whatever the L1 allocator put
    // next -- no fault, no watcher trip, just corruption.
    const uint32_t arena_bytes_per_core = static_cast<uint32_t>(l1_arena->aligned_size_per_bank());

    // Arena OFFSETS overlap between the halves on purpose; CB INDICES must not. An index is a
    // per-core hardware slot and every descriptor placed here lands on one program, so the two
    // halves have to have been built with disjoint ranges -- the merge does not renumber. Metal
    // rejects a collision at program construction, but names only the index; which half owns it is
    // the part that otherwise takes a debugger to recover.
    struct IndexClaim {
        const char* half;
        tt::tt_metal::CoreRangeSet cores;
    };
    std::map<uint8_t, IndexClaim> claimed;

    auto place_half = [&](ProgramDescriptor& half, const char* which) {
        uint32_t offset = 0;
        for (auto& cb : half.cbs) {
            TT_FATAL(
                cb.buffer == nullptr && cb.tensor == nullptr && cb.global_circular_buffer == nullptr,
                "a half handed over a circular buffer that is already backed by its own allocation; the merge owns "
                "CB placement");
            // Local and remote share one index space per core, exactly as metal's own check does.
            for (const auto* formats : {&cb.format_descriptors, &cb.remote_format_descriptors}) {
                for (const auto& format : *formats) {
                    const auto [it, inserted] = claimed.emplace(format.buffer_index, IndexClaim{which, cb.core_ranges});
                    TT_FATAL(
                        inserted || !it->second.cores.intersects(cb.core_ranges),
                        "circular buffer index {} is claimed twice on overlapping cores, by the {} half and the {} "
                        "half; one program gives an index to one buffer",
                        format.buffer_index,
                        it->second.half,
                        which);
                }
            }
            cb.buffer = l1_arena;
            cb.address_offset = offset;
            offset += (cb.total_size + alignment - 1) / alignment * alignment;
            TT_FATAL(
                offset <= arena_bytes_per_core,
                "the {} half's circular buffers need {} bytes of the shared L1 arena but a core owns only {}; "
                "either half growing its buffers, or a wider model shape, lands here",
                which,
                offset,
                arena_bytes_per_core);
            out.cbs.push_back(cb);
        }
        return offset;
    };

    const uint32_t fused_bytes = place_half(fused, "fused");
    const uint32_t unified_bytes = place_half(unified, "unified");
    // The fused half sets the floor: it sizes its buffers against hal::get_max_worker_l1_unreserved_size(),
    // a static ceiling rather than this device's allocator base, so it does not shrink when the base
    // rises. The unified half does re-fit, and sits well under. Anything that wants L1 back from this
    // op -- a larger kernel-config ring, say -- has to come from the fused half's blocking.
    return std::max(fused_bytes, unified_bytes);
}

// One binary gets one processor configuration, so where the halves disagree the merge has to
// choose, and a wrong choice here is wrong numbers with no error.
//
// bfp8_pack_precise is the one field they genuinely differ on: the fused half sets it, the unified
// half leaves it clear. The merged program keeps it SET for the fused half, and
// mark_unified_pack_precision hands the unified half's circular buffers back their truncated
// packing, so each half packs bit-for-bit as its standalone op does.
//
// Every other field must already agree. Taking a silent majority on math fidelity or the dst
// accumulator would change one half's arithmetic without any signal.
void reconcile_config(const KernelDescriptor& fused, const KernelDescriptor& unified, KernelDescriptor& merged) {
    const auto* f = std::get_if<tt::tt_metal::ComputeConfigDescriptor>(&fused.config);
    if (f == nullptr) {
        return;  // Data-movement kernels carry nothing that can disagree.
    }
    const auto& u = std::get<tt::tt_metal::ComputeConfigDescriptor>(unified.config);
    TT_FATAL(
        f->math_fidelity == u.math_fidelity,
        "the halves disagree on math fidelity ({} vs {}); one compute binary has one setting",
        static_cast<int>(f->math_fidelity),
        static_cast<int>(u.math_fidelity));
    TT_FATAL(
        f->fp32_dest_acc_en == u.fp32_dest_acc_en,
        "the halves disagree on fp32_dest_acc_en ({} vs {}); it also reaches the kernels as a define",
        f->fp32_dest_acc_en,
        u.fp32_dest_acc_en);
    TT_FATAL(
        f->dst_full_sync_en == u.dst_full_sync_en,
        "the halves disagree on dst_full_sync_en ({} vs {})",
        f->dst_full_sync_en,
        u.dst_full_sync_en);
    TT_FATAL(
        f->math_approx_mode == u.math_approx_mode,
        "the halves disagree on math_approx_mode ({} vs {})",
        f->math_approx_mode,
        u.math_approx_mode);

    auto& out = std::get<tt::tt_metal::ComputeConfigDescriptor>(merged.config);
    out.bfp8_pack_precise = f->bfp8_pack_precise || u.bfp8_pack_precise;
    TT_FATAL(f->unpack_to_dest_mode == u.unpack_to_dest_mode, "the halves disagree on unpack_to_dest_mode");
}

// One merged kernel from the two halves' descriptors for the same RISC-V role.
//
// The fused half keeps index 0 of both argument lists so its body needs no rebasing; the unified
// half's indices shift by the length of the fused block, which is exactly what the merged binary
// was compiled with. Runtime args are padded to a uniform fused block length per role so that
// shift is one compile-time constant rather than a per-core value.
KernelDescriptor merge_kernel(
    const KernelDescriptor& fused,
    const KernelDescriptor& unified,
    const std::string& source,
    bool run_fused_pass,
    const PassBarrierPlan& barrier,
    bool is_coordinator_kernel,
    uint32_t barrier_semaphore_id,
    uint32_t shared_semaphore_count,
    const WeightTablePlan& weight_table,
    uint32_t weight_table_cb,
    uint32_t weight_table_bytes,
    MergeReport::Bases& bases_out) {
    TT_FATAL(
        fused.core_ranges == unified.core_ranges,
        "the two halves place this kernel on different cores; a merged binary runs on one grid");
    TT_FATAL(
        fused.config.index() == unified.config.index(),
        "the two halves disagree on this kernel's processor class, so they cannot share a binary");

    KernelDescriptor merged = fused;
    merged.kernel_source = source;
    merged.source_type = KernelDescriptor::SourceType::FILE_PATH;

    // Compile-time args: fused block, then unified's at the base the binary was built with.
    const uint32_t ct_base = static_cast<uint32_t>(fused.compile_time_args.size());
    merged.compile_time_args.insert(
        merged.compile_time_args.end(), unified.compile_time_args.begin(), unified.compile_time_args.end());
    merged.defines.emplace_back("HYB_UNIFIED_CT_BASE", std::to_string(ct_base));

    // Only the unified half uses named compile-time args, so there is nothing to collide with.
    TT_FATAL(
        fused.named_compile_time_args.empty(),
        "the fused half grew named compile-time args; the merge would have to disambiguate them against the unified "
        "half's");
    merged.named_compile_time_args = unified.named_compile_time_args;

    // Defines: both halves derive them from the same op-level activation and bias choice, so a key
    // they share must agree. One that does not would silently compile one half wrong.
    for (const auto& [key, value] : unified.defines) {
        auto it =
            std::find_if(merged.defines.begin(), merged.defines.end(), [&](const auto& d) { return d.first == key; });
        if (it == merged.defines.end()) {
            merged.defines.emplace_back(key, value);
        } else {
            TT_FATAL(
                it->second == value,
                "the two halves define {} differently ({} vs {}); one binary can only carry one value",
                key,
                it->second,
                value);
        }
    }

    // A uniform fused block per role, so the unified half's runtime base is a compile-time
    // constant. Per-core fused lists differ in length (the mcast and per-row blocks vary), and a
    // per-core base would have to be read from L1 before any argument could be fetched.
    uint32_t fused_block = 0;
    for (const auto& [core, args] : fused.runtime_args) {
        fused_block = std::max(fused_block, static_cast<uint32_t>(args.size()));
    }
    merged.defines.emplace_back("HYB_UNIFIED_RT_BASE", std::to_string(fused_block));
    bases_out.ct = ct_base;
    bases_out.rt = fused_block;

    uint32_t unified_block = 0;
    for (const auto& [core, args] : unified.runtime_args) {
        unified_block = std::max(unified_block, static_cast<uint32_t>(args.size()));
    }

    std::map<CoreCoord, const KernelDescriptor::CoreRuntimeArgs*> unified_by_core;
    for (const auto& [core, args] : unified.runtime_args) {
        unified_by_core.emplace(core, &args);
    }
    for (auto& [core, args] : merged.runtime_args) {
        args.resize(fused_block, 0);
        const auto it = unified_by_core.find(core);
        TT_FATAL(
            it != unified_by_core.end(),
            "core {} carries fused runtime args but no unified ones; the halves must cover the same cores",
            core.str());
        args.insert(args.end(), it->second->begin(), it->second->end());
    }
    TT_FATAL(
        merged.runtime_args.size() == unified.runtime_args.size(),
        "the halves disagree on how many cores carry runtime args ({} vs {})",
        merged.runtime_args.size(),
        unified.runtime_args.size());

    // Buffer bindings name an argument POSITION, so the unified half's move with its block. Left
    // unshifted they would patch the fused half's slots on every program-cache hit.
    for (const auto& binding : unified.buffer_bindings) {
        merged.buffer_bindings.push_back(
            tt::tt_metal::BufferBinding{binding.core, binding.arg_idx + fused_block, binding.buffer});
    }
    // Common runtime args are not rebased: both halves read the same buffer bases from one block of one layout
    // (routed_expert_common_args), so the merged kernel keeps a single copy -- `merged` already holds the fused
    // half's. A role that only one half carries (the compute kernels carry none) contributes its own.
    if (merged.common_runtime_args.empty()) {
        merged.common_runtime_args = unified.common_runtime_args;
        merged.common_buffer_bindings = unified.common_buffer_bindings;
    } else if (!unified.common_runtime_args.empty()) {
        TT_FATAL(
            unified.common_runtime_args == fused.common_runtime_args,
            "the two halves carry different common runtime args ({} vs {} words); the merged kernel has one block "
            "both read unrebased",
            unified.common_runtime_args.size(),
            fused.common_runtime_args.size());
    }

    reconcile_config(fused, unified, merged);
    // The data-movement kernels at O2, the level each half has alone, not the Os that would save ring:
    // both halves issue their DRAM weight reads back to back, and Os cost the fused half 2-6 us per
    // expert and the unified half up to 1.4x at 512 tokens. The compute kernel keeps its default O3,
    // trimmed where it can afford it in hybrid_compute.cpp.
    //
    // The JIT cache does not key on the opt level, so a change here needs those kernels' cache
    // entries cleared before it shows on the device.
    if (!std::holds_alternative<tt::tt_metal::ComputeConfigDescriptor>(merged.config)) {
        merged.opt_level = tt::tt_metal::KernelBuildOptLevel::O2;
    }
    if (run_fused_pass) {
        merged.defines.emplace_back("HYB_RUN_FUSED_PASS", "1");
    }
    // The barrier is a NoC rendezvous and a TRISC has no NoC, so hybrid_pass_barrier() is empty on
    // the compute kernel. Handing it the block anyway spends ring on arguments nothing reads, and
    // the ring is what this op is short of. The define goes with the args: without a block to
    // point at, a base is a lie.
    const bool runs_barrier = !std::holds_alternative<tt::tt_metal::ComputeConfigDescriptor>(merged.config);
    if (run_fused_pass && runs_barrier) {
        // The barrier's own runtime-arg block, after both halves'. Appended per core because only
        // one core is the master; everything else in it is grid-wide.
        const uint32_t barrier_base = static_cast<uint32_t>(fused_block + unified_block);
        merged.defines.emplace_back("HYB_BARRIER_RT_BASE", std::to_string(barrier_base));
        for (auto& [core, args] : merged.runtime_args) {
            args.resize(barrier_base, 0);
            // Coordinator, not just master CORE: both data-movement kernels run this body, and a
            // second one entering the master block would re-zero the shared semaphores after
            // the second pass had already started on them.
            args.push_back(static_cast<uint32_t>(is_coordinator_kernel && core == barrier.master_logical));
            args.push_back(barrier.master_noc_x);
            args.push_back(barrier.master_noc_y);
            args.push_back(barrier.rect_x_start);
            args.push_back(barrier.rect_y_start);
            args.push_back(barrier.rect_x_end);
            args.push_back(barrier.rect_y_end);
            args.push_back(barrier.num_receivers);
            args.push_back(barrier.total_arrivals);
            args.push_back(barrier_semaphore_id);
            args.push_back(shared_semaphore_count);
        }
    }
    // Both data-movement kernels read the weight table's L1 page; see kernels/hybrid_weight_table.hpp.
    if (weight_table.buffer != nullptr && runs_barrier) {
        merged.defines.emplace_back("HYB_WEIGHT_TABLE", "1");
        merged.defines.emplace_back("HYB_WEIGHT_TABLE_CB", std::to_string(weight_table_cb));
        merged.defines.emplace_back("HYB_WEIGHT_TABLE_BYTES", std::to_string(weight_table_bytes));
        // Only the reader loads it, so only the reader takes the address. Bound like any other
        // buffer argument, so a cache hit re-patches it.
        if (is_coordinator_kernel) {
            std::optional<uint32_t> index;
            for (auto& [core, args] : merged.runtime_args) {
                TT_FATAL(
                    !index.has_value() || *index == args.size(),
                    "the weight table's runtime arg must sit at one index on every core");
                index = static_cast<uint32_t>(args.size());
                args.push_back(static_cast<uint32_t>(weight_table.buffer->address()));
                merged.buffer_bindings.push_back(tt::tt_metal::BufferBinding{core, *index, weight_table.buffer});
            }
            TT_FATAL(index.has_value(), "the reader runs on no core, so nothing can load the weight table");
            merged.defines.emplace_back("HYB_WEIGHT_TABLE_RT", std::to_string(*index));
        }
    }
    return merged;
}

size_t compute_role() { return KernelDescriptor::ConfigDescriptor(tt::tt_metal::ComputeConfigDescriptor{}).index(); }

// The merged compute binary packs block-float the precise way whenever the fused half does (see
// reconcile_config). Naming the unified half's CB indices lets the kernel give those back the
// truncated packing the unified half is built with alone (hybrid_pack_precision.hpp), so each half
// packs exactly as its standalone op does.
void mark_unified_pack_precision(
    const ProgramDescriptor& unified, const KernelDescriptor& unified_compute, ProgramDescriptor& merged) {
    const auto& own = std::get<tt::tt_metal::ComputeConfigDescriptor>(unified_compute.config);
    for (auto& kernel : merged.kernels) {
        const auto* config = std::get_if<tt::tt_metal::ComputeConfigDescriptor>(&kernel.config);
        if (config == nullptr || config->bfp8_pack_precise == own.bfp8_pack_precise) {
            continue;
        }
        TT_FATAL(!own.bfp8_pack_precise, "the merged binary packs less precisely than the unified half asked for");
        uint64_t mask = 0;
        for (const auto& cb : unified.cbs) {
            for (const auto& format : cb.format_descriptors) {
                TT_FATAL(
                    format.buffer_index < 64, "CB index {} does not fit the pack-precision mask", format.buffer_index);
                mask |= uint64_t{1} << format.buffer_index;
            }
        }
        kernel.defines.emplace_back("HYB_APPROX_PACK_CB_MASK", fmt::format("{:#x}ull", mask));
    }
}

// The kernels a half emits, keyed by the processor class they run on.
std::map<size_t, const KernelDescriptor*> index_by_role(const ProgramDescriptor& half, const char* which) {
    std::map<size_t, const KernelDescriptor*> by_role;
    for (const auto& kernel : half.kernels) {
        const auto [it, inserted] = by_role.emplace(kernel.config.index(), &kernel);
        TT_FATAL(inserted, "the {} half emits two kernels for the same processor class", which);
    }
    return by_role;
}

}  // namespace

tt::tt_metal::ProgramDescriptor merge_halves(
    const tt::tt_metal::distributed::MeshDevice& device,
    ProgramDescriptor fused,
    ProgramDescriptor unified,
    const MergedKernelSources& sources,
    bool run_fused_pass,
    tt::tt_metal::Buffer* l1_arena,
    const PassBarrierPlan& barrier,
    const WeightTablePlan& weight_table,
    MergeReport& report) {
    TT_FATAL(
        !run_fused_pass || l1_arena != nullptr,
        "the fused pass runs, so both halves' circular buffers need the shared L1 arena to be laid over");

    const auto device_props = tt::tt_metal::experimental::get_device_properties(device);
    ProgramDescriptor merged;
    report.barrier_semaphore_id = merge_semaphores(fused, unified, merged);
    report.semaphore_count = static_cast<uint32_t>(merged.semaphores.size());
    report.arena_bytes_per_core = overlay_circular_buffers(
        fused, unified, run_fused_pass, l1_arena, device_props.node_local_mem_alignment(), merged);

    // The weight table's page goes PAST both halves' buffers, not over them: it is loaded once,
    // before the first pass, and read by both. Its index is the next one up, so the program's CB
    // config -- which spans every index up to the highest -- grows by one entry and no more.
    uint32_t weight_table_cb = 0;
    uint32_t weight_table_bytes = 0;
    if (weight_table.buffer != nullptr) {
        TT_FATAL(run_fused_pass && !merged.cbs.empty(), "only a merged program reads the weight table");
        uint32_t highest = 0;
        for (const auto& cb : merged.cbs) {
            for (const auto& format : cb.format_descriptors) {
                highest = std::max<uint32_t>(highest, format.buffer_index);
            }
        }
        weight_table_cb = highest + 1;
        TT_FATAL(
            weight_table_cb < device_props.num_dataflow_buffers(),
            "no circular-buffer index is left for the weight table");
        const uint32_t dram_alignment = device_props.dram_alignment();
        weight_table_bytes =
            (3 * weight_table.experts_per_chip * static_cast<uint32_t>(sizeof(uint32_t)) + dram_alignment - 1) /
            dram_alignment * dram_alignment;
        const uint32_t offset = report.arena_bytes_per_core;
        TT_FATAL(
            offset + weight_table_bytes <= l1_arena->aligned_size_per_bank(),
            "the weight table's {} bytes do not fit past both halves' {} bytes of the {}-byte L1 arena",
            weight_table_bytes,
            offset,
            l1_arena->aligned_size_per_bank());
        tt::tt_metal::CBDescriptor table_cb{
            .total_size = weight_table_bytes,
            .core_ranges = merged.cbs.front().core_ranges,
            .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(weight_table_cb),
                .data_format = tt::DataFormat::UInt32,
                .page_size = weight_table_bytes,
            }},
        };
        table_cb.buffer = l1_arena;
        table_cb.address_offset = offset;
        merged.cbs.push_back(std::move(table_cb));
        report.arena_bytes_per_core = offset + weight_table_bytes;
    }

    const auto fused_by_role = index_by_role(fused, "fused");
    const auto unified_by_role = index_by_role(unified, "unified");
    TT_FATAL(
        fused_by_role.size() == unified_by_role.size(),
        "the halves run on a different number of processor classes ({} vs {}), so they cannot be paired",
        fused_by_role.size(),
        unified_by_role.size());

    // Reader, writer and compute, matched by processor class rather than by emission order.
    const std::map<size_t, const std::string*> source_for_role = {
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::ReaderConfigDescriptor{}).index(), &sources.reader},
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::WriterConfigDescriptor{}).index(), &sources.writer},
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::ComputeConfigDescriptor{}).index(), &sources.compute},
    };
    // Keyed by processor class, never by emission or map order: the bases differ per role and
    // attributing one role's to another would be silent.
    const std::map<size_t, MergeReport::Bases*> bases_for_role = {
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::ReaderConfigDescriptor{}).index(), &report.reader},
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::WriterConfigDescriptor{}).index(), &report.writer},
        {KernelDescriptor::ConfigDescriptor(tt::tt_metal::ComputeConfigDescriptor{}).index(), &report.compute},
    };

    for (const auto& [role, fused_kernel] : fused_by_role) {
        const auto unified_it = unified_by_role.find(role);
        TT_FATAL(unified_it != unified_by_role.end(), "the unified half has no kernel for processor class {}", role);
        const auto source_it = source_for_role.find(role);
        TT_FATAL(source_it != source_for_role.end(), "no merged kernel source for processor class {}", role);
        const auto bases_it = bases_for_role.find(role);
        TT_FATAL(bases_it != bases_for_role.end(), "no report slot for processor class {}", role);

        merged.kernels.push_back(merge_kernel(
            *fused_kernel,
            *unified_it->second,
            *source_it->second,
            run_fused_pass,
            barrier,
            /*is_coordinator_kernel=*/role ==
                KernelDescriptor::ConfigDescriptor(tt::tt_metal::ReaderConfigDescriptor{}).index(),
            report.barrier_semaphore_id,
            /*shared_semaphore_count=*/report.barrier_semaphore_id,
            weight_table,
            weight_table_cb,
            weight_table_bytes,
            *bases_it->second));
    }
    mark_unified_pack_precision(unified, *unified_by_role.at(compute_role()), merged);
    // The merged compute binary has 37-39 CBs, near the kernel config buffer limit: main's code size.
    for (auto& kernel : merged.kernels) {
        if (kernel.config.index() == compute_role()) {
            kernel.defines.emplace_back("LLK_SIZE_MODE", "1");
        }
    }
    return merged;
}

void compact_runtime_args(tt::tt_metal::ProgramDescriptor& desc) {
    for (auto& kernel : desc.kernels) {
        if (!kernel.kernel_source.ends_with("hybrid_reader.cpp") &&
            !kernel.kernel_source.ends_with("hybrid_writer.cpp")) {
            continue;
        }
        auto& per_core = kernel.runtime_args;
        if (per_core.empty()) {
            continue;
        }
        size_t count = 0;
        for (const auto& [core, args] : per_core) {
            count = std::max(count, args.size());
        }
        // A list shorter than the longest reads nothing past its own end, so padding it does not change what it reads.
        for (auto& [core, args] : per_core) {
            args.resize(count, 0);
        }
        // A buffer-bound slot is re-patched on a program-cache hit. Bound to one buffer on every core it is shared and
        // re-patched once as a common binding; otherwise it stays per core.
        std::vector<uint32_t> bound_cores(count, 0);
        std::vector<tt::tt_metal::Buffer*> bound_buffer(count, nullptr);
        std::vector<bool> mixed(count, false);
        for (const auto& binding : kernel.buffer_bindings) {
            const uint32_t i = binding.arg_idx;
            mixed[i] = mixed[i] || (bound_cores[i] != 0 && bound_buffer[i] != binding.buffer);
            bound_buffer[i] = binding.buffer;
            ++bound_cores[i];
        }
        std::vector<bool> bound(count, false);
        for (size_t i = 0; i < count; ++i) {
            bound[i] = bound_cores[i] != 0 && (mixed[i] || bound_cores[i] != per_core.size());
        }

        // A value that varies only along one axis of cores is a function of the core's logical y (or x), which the
        // kernel knows: kept as a common table over that axis -- or, linear in it, as the line's two coefficients --
        // it is no longer part of every core's list. The common arguments share the kernel-config ring with the
        // binaries, so the cheaper form wins and identical tables are stored once.
        uint32_t axis_min[2] = {std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()};
        uint32_t axis_max[2] = {0, 0};
        for (const auto& [core, args] : per_core) {
            const uint32_t at[2] = {static_cast<uint32_t>(core.y), static_cast<uint32_t>(core.x)};
            for (int axis = 0; axis < 2; ++axis) {
                axis_min[axis] = std::min(axis_min[axis], at[axis]);
                axis_max[axis] = std::max(axis_max[axis], at[axis]);
            }
        }
        // The value of slot i for each position along `axis` (0: rows, 1: columns), if it depends on nothing else.
        const auto along = [&](size_t i, int axis) -> std::optional<std::vector<uint32_t>> {
            std::vector<uint32_t> line(axis_max[axis] - axis_min[axis] + 1, 0);
            std::vector<bool> seen(line.size(), false);
            for (const auto& [core, args] : per_core) {
                const uint32_t at = (axis == 0 ? core.y : core.x) - axis_min[axis];
                if (seen[at] && line[at] != args[i]) {
                    return std::nullopt;
                }
                seen[at] = true;
                line[at] = args[i];
            }
            return line;
        };
        // a, b with line[k] == a + b * (axis_min + k) for every position a core sits at, in uint32 arithmetic.
        const auto linear = [&](int axis, const std::vector<uint32_t>& line) -> std::optional<std::array<uint32_t, 2>> {
            std::vector<bool> present(line.size(), false);
            for (const auto& [core, args] : per_core) {
                present[(axis == 0 ? core.y : core.x) - axis_min[axis]] = true;
            }
            std::optional<size_t> first;
            std::optional<uint32_t> slope;
            for (size_t k = 0; k < line.size(); ++k) {
                if (!present[k]) {
                    continue;
                }
                if (!first) {
                    first = k;
                    continue;
                }
                if (!slope) {
                    slope = (line[k] - line[*first]) / static_cast<uint32_t>(k - *first);
                }
                if (line[k] != line[*first] + *slope * static_cast<uint32_t>(k - *first)) {
                    return std::nullopt;
                }
            }
            if (!slope) {
                return std::nullopt;
            }
            const uint32_t origin = axis_min[axis] + static_cast<uint32_t>(*first);
            return std::array<uint32_t, 2>{line[*first] - *slope * origin, *slope};
        };

        const auto table_base = static_cast<uint32_t>(kernel.common_runtime_args.size());
        const auto shared_base = table_base + static_cast<uint32_t>(count);
        std::vector<uint32_t> table(count);
        std::vector<uint32_t> shared;
        std::map<std::pair<int, std::vector<uint32_t>>, uint32_t> stored_lines;
        std::vector<int64_t> compact_slot(count, -1);
        uint32_t next_slot = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t value = per_core.front().second[i];
            const bool same_everywhere =
                !bound[i] && std::all_of(per_core.begin(), per_core.end(), [&](const auto& entry) {
                    return entry.second[i] == value;
                });
            const auto slot = shared_base + static_cast<uint32_t>(shared.size());
            if (same_everywhere) {
                table[i] = hybrid_rt_entry(kHybridRtShared, slot);
                shared.push_back(value);
                if (bound_cores[i] != 0) {
                    kernel.common_buffer_bindings.push_back({slot, bound_buffer[i]});
                }
                continue;
            }
            bool placed = false;
            for (int axis = 0; axis < 2 && !placed && bound_cores[i] == 0; ++axis) {
                const auto line = along(i, axis);
                if (!line) {
                    continue;
                }
                if (const auto ab = linear(axis, *line)) {
                    table[i] = hybrid_rt_entry(axis == 0 ? kHybridRtLinearInRow : kHybridRtLinearInColumn, slot);
                    shared.insert(shared.end(), ab->begin(), ab->end());
                    placed = true;
                    continue;
                }
                // The kernel indexes the table by its absolute coordinate, so the entry points axis_min before it.
                auto [stored, inserted] = stored_lines.emplace(std::pair{axis, *line}, slot);
                if (inserted) {
                    shared.insert(shared.end(), line->begin(), line->end());
                }
                TT_FATAL(
                    stored->second >= axis_min[axis], "hybrid routed expert: a common table starts before its axis");
                table[i] =
                    hybrid_rt_entry(axis == 0 ? kHybridRtPerRow : kHybridRtPerColumn, stored->second - axis_min[axis]);
                placed = true;
            }
            if (!placed) {
                compact_slot[i] = next_slot;
                table[i] = hybrid_rt_entry(kHybridRtPerCore, next_slot++);
            }
        }
        TT_FATAL(
            (shared_base + shared.size()) <= kHybridRtSlotMask,
            "hybrid routed expert: {} common runtime args do not fit the table",
            shared_base + shared.size());

        for (auto& [core, args] : per_core) {
            std::vector<uint32_t> compact;
            compact.reserve(next_slot);
            for (size_t i = 0; i < count; ++i) {
                if (compact_slot[i] >= 0) {
                    compact.push_back(args[i]);
                }
            }
            args = std::move(compact);
        }
        auto& bindings = kernel.buffer_bindings;
        bindings.erase(
            std::remove_if(
                bindings.begin(),
                bindings.end(),
                [&](const auto& binding) { return compact_slot[binding.arg_idx] < 0; }),
            bindings.end());
        for (auto& binding : kernel.buffer_bindings) {
            binding.arg_idx = static_cast<uint32_t>(compact_slot[binding.arg_idx]);
        }
        kernel.common_runtime_args.insert(kernel.common_runtime_args.end(), table.begin(), table.end());
        kernel.common_runtime_args.insert(kernel.common_runtime_args.end(), shared.begin(), shared.end());
        kernel.defines.emplace_back("HYB_RTX_CRT", std::to_string(table_base));
        kernel.defines.emplace_back("HYB_RTX_COUNT", std::to_string(count));
    }
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::hybrid_routed_expert_ffn
