// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "prepared_program.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <variant>

#include <tt-metalium/mesh_buffer.hpp>

#include "device/prepared_program_device_operation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::operations::generic {
// (generic_op's structural descriptor hash: defined in generic_op_device_operation.cpp, declared where used)
ttsl::hash::hash_t compute_program_descriptor_hash(const tt::tt_metal::ProgramDescriptor& program_descriptor);
}  // namespace ttnn::operations::generic

namespace ttnn::operations::bringup::prepared_program {

namespace {
// (indirect option) the scalar table: uint32 [.., 64], one 256 B page (kernels/pp_scalars.hpp TABLE_WORDS / BYTES)
constexpr uint32_t TABLE_WORDS = 64;
constexpr uint32_t TABLE_BYTES = TABLE_WORDS * sizeof(uint32_t);

bool is_compute(const tt::tt_metal::KernelDescriptor& kd) {
    return std::holds_alternative<tt::tt_metal::ComputeConfigDescriptor>(kd.config);
}

// whether runtime arg `arg` (COMMON_ARG: a common one) exists on any core of the kernel
bool kernel_has_arg(const tt::tt_metal::KernelDescriptor& kd, uint32_t arg) {
    if (arg & COMMON_ARG) {
        return (arg & ~COMMON_ARG) < kd.common_runtime_args.size();
    }
    for (const auto& [core, args] : kd.runtime_args) {
        if (arg < args.size()) {
            return true;
        }
    }
    return false;
}

// the kernel's source text (inline, or the file under TT_METAL_HOME / as given); empty when unreadable (not checked)
std::string source_text(const tt::tt_metal::KernelDescriptor& kd) {
    if (kd.source_type == tt::tt_metal::KernelDescriptor::SourceType::SOURCE_CODE) {
        return kd.kernel_source;
    }
    std::vector<std::filesystem::path> paths;
    if (const char* home = std::getenv("TT_METAL_HOME")) {
        paths.emplace_back(std::filesystem::path(home) / kd.kernel_source);
    }
    paths.emplace_back(kd.kernel_source);
    for (const auto& path : paths) {
        std::ifstream f(path);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            return ss.str();
        }
    }
    return {};
}

// the highest CB index < 32 no CB of the program uses (the scratch page of the table)
uint8_t free_cb_index(const tt::tt_metal::ProgramDescriptor& pd) {
    std::array<bool, 32> used{};
    for (const auto& cb : pd.cbs) {
        for (const auto* fds : {&cb.format_descriptors, &cb.remote_format_descriptors}) {
            for (const auto& f : *fds) {
                if (f.buffer_index < used.size()) {
                    used[f.buffer_index] = true;
                }
            }
        }
    }
    for (int i = static_cast<int>(used.size()) - 1; i >= 0; --i) {
        if (!used[i]) {
            return static_cast<uint8_t>(i);
        }
    }
    TT_THROW("prepared_program: no free CB index below 32 for the scalar table's scratch page");
}

// (indirect option) rewrites the descriptor for the indirect slots and returns the internal value slots it adds: per
// indirect slot j a (mul, add) pair of common runtime args = value slots n_values + 2 j, + 2 j + 1
std::vector<ValueSlot> apply_indirect(
    tt::tt_metal::experimental::MeshProgramDescriptor& desc,
    const std::vector<ValueSlot>& value_slots,
    const std::vector<uint32_t>& indirect,
    size_t n_values,
    const Tensor& table) {
    TT_FATAL(
        table.dtype() == DataType::UINT32 && table.layout() == Layout::ROW_MAJOR,
        "prepared_program: the scalar table must be uint32 ROW_MAJOR");
    TT_FATAL(
        table.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM && !table.memory_config().is_sharded(),
        "prepared_program: the scalar table must be DRAM interleaved");
    TT_FATAL(
        table.logical_shape()[-1] == TABLE_WORDS && table.logical_shape().volume() == TABLE_WORDS &&
            table.mesh_buffer().get_reference_buffer()->aligned_page_size() == TABLE_BYTES,
        "prepared_program: the scalar table must be one page of {} uint32 words (shape {})",
        TABLE_WORDS,
        table.logical_shape());
    const uint32_t table_addr = static_cast<uint32_t>(table.mesh_buffer().address());

    // each indirect slot's (kernel, arg)
    std::vector<ValueSlot> ind;
    for (const uint32_t s : indirect) {
        TT_FATAL(
            s < n_values, "prepared_program: indirect slot {} is not a value slot (prepared with {})", s, n_values);
        const ValueSlot* hit = nullptr;
        for (const auto& v : value_slots) {
            if (v.slot == s) {
                TT_FATAL(hit == nullptr, "prepared_program: value slot {} names two runtime args", s);
                hit = &v;
            }
        }
        TT_FATAL(hit != nullptr, "prepared_program: indirect slot {} has no (kernel, arg)", s);
        for (const auto& v : ind) {
            TT_FATAL(v.slot != s, "prepared_program: indirect slot {} listed twice", s);
        }
        ind.push_back(*hit);
    }

    std::vector<ValueSlot> internal;
    std::vector<int64_t>
        base_of;  // per kernel index: its appended block's first common arg (the same in every program)
    for (auto& [range, pd] : desc.mesh_programs) {
        const uint32_t nk = pd.kernels.size();
        base_of.resize(std::max<size_t>(base_of.size(), nk), -1);
        std::vector<std::vector<uint32_t>> kargs(nk), kjs(nk);
        for (uint32_t j = 0; j < ind.size(); ++j) {
            const uint32_t k = ind[j].kernel;
            if (k < nk && kernel_has_arg(pd.kernels[k], ind[j].arg)) {
                kargs[k].push_back(ind[j].arg);
                kjs[k].push_back(j);
            }
        }
        int compute_k = -1;
        for (uint32_t k = 0; k < nk; ++k) {
            if (!kargs[k].empty() && is_compute(pd.kernels[k])) {
                TT_FATAL(
                    compute_k < 0, "prepared_program: indirect slots on two compute kernels ({}, {})", compute_k, k);
                compute_k = static_cast<int>(k);
            }
        }
        int stager = -1;  // the data-movement kernel that pushes the table page to the compute kernel
        if (compute_k >= 0) {
            for (uint32_t k = 0; k < nk && stager < 0; ++k) {
                if (!is_compute(pd.kernels[k]) &&
                    pd.kernels[k].core_ranges.contains(pd.kernels[compute_k].core_ranges)) {
                    stager = static_cast<int>(k);
                }
            }
            TT_FATAL(
                stager >= 0,
                "prepared_program: compute kernel {} has indirect slots but no data-movement kernel covers its cores",
                compute_k);
        }
        bool any = false;
        for (uint32_t k = 0; k < nk; ++k) {
            any = any || !kargs[k].empty();
        }
        if (!any) {
            continue;
        }
        const uint8_t cb = free_cb_index(pd);
        tt::tt_metal::CoreRangeSet cores;
        for (uint32_t k = 0; k < nk; ++k) {
            if (kargs[k].empty() && static_cast<int>(k) != stager) {
                continue;
            }
            auto& kd = pd.kernels[k];
            const std::string src = source_text(kd);
            TT_FATAL(
                src.empty() || src.find("PP_RESOLVE_SCALARS") != std::string::npos,
                "prepared_program: kernel {} reads indirect values but its source never calls PP_RESOLVE_SCALARS()",
                k);
            const uint32_t base = kd.common_runtime_args.size();
            TT_FATAL(
                base_of[k] < 0 || base_of[k] == base,
                "prepared_program: kernel {} has {} common args in one mesh program, {} in another",
                k,
                base,
                base_of[k]);
            const bool first = base_of[k] < 0;
            base_of[k] = base;
            kd.common_runtime_args.push_back(table_addr);  // (an io tensor's address: patched like any)
            std::string list;
            for (size_t i = 0; i < kargs[k].size(); ++i) {
                kd.common_runtime_args.push_back(1u);  // mul
                kd.common_runtime_args.push_back(0u);  // add
                if (first) {
                    const uint32_t j = kjs[k][i];
                    internal.push_back(ValueSlot{
                        .kernel = k,
                        .arg = static_cast<uint32_t>(base + 1 + 2 * i) | COMMON_ARG,
                        .slot = static_cast<uint32_t>(n_values + 2 * j)});
                    internal.push_back(ValueSlot{
                        .kernel = k,
                        .arg = static_cast<uint32_t>(base + 2 + 2 * i) | COMMON_ARG,
                        .slot = static_cast<uint32_t>(n_values + 2 * j + 1)});
                }
                list += fmt::format("{}{:#x}u", i ? "," : "", kargs[k][i]);
            }
            kd.defines.emplace_back("PP_SCALARS", "1");
            kd.defines.emplace_back("PP_IND_N", std::to_string(kargs[k].size()));
            kd.defines.emplace_back("PP_IND_ARGS", list.empty() ? "0" : list);
            kd.defines.emplace_back("PP_IND_CBASE", std::to_string(base));
            kd.defines.emplace_back("PP_TABLE_CB", std::to_string(cb));
            if (static_cast<int>(k) == stager) {
                kd.defines.emplace_back("PP_TABLE_STAGE", "1");
            }
            cores = cores.merge(kd.core_ranges);
        }
        tt::tt_metal::CBDescriptor scratch{.total_size = TABLE_BYTES, .core_ranges = cores};
        scratch.format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
            .buffer_index = cb, .data_format = tt::DataFormat::UInt32, .page_size = TABLE_BYTES});
        pd.cbs.push_back(std::move(scratch));
    }
    TT_FATAL(!internal.empty(), "prepared_program: no indirect slot matches a runtime arg of any kernel");
    return internal;
}
}  // namespace

int Prepared::program_of(const ttnn::MeshCoordinate& coord) const {
    for (size_t i = 0; i < desc.mesh_programs.size(); ++i) {
        if (desc.mesh_programs[i].first.contains(coord)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

size_t Prepared::patch_count() const {
    size_t n = 0;
    for (size_t i = 0; i < rt.size(); ++i) {
        n += rt[i].size() + crt[i].size() + cbs[i].size() + (i < val.size() ? val[i].size() : 0) +
             (i < cval.size() ? cval[i].size() : 0);
    }
    return n;
}

std::shared_ptr<const Prepared> prepare(
    tt::tt_metal::experimental::MeshProgramDescriptor desc,
    const std::vector<Tensor>& io_tensors,
    const std::vector<ValueSlot>& user_value_slots,
    const std::vector<uint32_t>& indirect,
    int scalar_table) {
    TT_FATAL(!io_tensors.empty(), "prepared_program: io_tensors must hold at least the output (last)");
    TT_FATAL(!desc.mesh_programs.empty(), "prepared_program: an empty MeshProgramDescriptor");
    auto p = std::make_shared<Prepared>();
    p->n_io = io_tensors.size();
    for (const auto& v : user_value_slots) {
        p->n_values = std::max<size_t>(p->n_values, v.slot + 1);
    }
    // (indirect option) the descriptor rewritten for the table, and the internal (mul, add) value slots it adds
    std::vector<ValueSlot> value_slots = user_value_slots;
    if (!indirect.empty()) {
        TT_FATAL(
            scalar_table >= 0 && static_cast<size_t>(scalar_table) < io_tensors.size(),
            "prepared_program: indirect slots need scalar_table, the table's position in io_tensors (got {})",
            scalar_table);
        const auto internal = apply_indirect(desc, user_value_slots, indirect, p->n_values, io_tensors[scalar_table]);
        value_slots.insert(value_slots.end(), internal.begin(), internal.end());
        p->indirect = indirect;
        p->table_io = scalar_table;
    }
    auto value_slot_of = [&](uint32_t k, uint32_t i) -> int {
        for (const auto& v : value_slots) {
            if (v.kernel == k && v.arg == i) {
                return static_cast<int>(v.slot);
            }
        }
        return -1;
    };

    // the io tensors' addresses and buffers; the same tensor at two positions maps to its first; two distinct
    // tensors at one address cannot be told apart from a runtime arg
    std::vector<uint32_t> addr(io_tensors.size());
    std::vector<tt::tt_metal::Buffer*> buf(io_tensors.size());
    for (size_t j = 0; j < io_tensors.size(); ++j) {
        TT_FATAL(io_tensors[j].is_allocated(), "prepared_program: io tensor {} is not allocated", j);
        addr[j] = static_cast<uint32_t>(io_tensors[j].mesh_buffer().address());
        buf[j] = io_tensors[j].mesh_buffer().get_reference_buffer();
    }
    auto io_at = [&](uint32_t v, auto&& where) -> int {
        int hit = -1;
        for (size_t j = 0; j < addr.size(); ++j) {
            if (addr[j] != v) {
                continue;
            }
            if (hit < 0) {
                hit = static_cast<int>(j);
            } else {
                TT_FATAL(
                    buf[j] == buf[hit],
                    "prepared_program: io tensors {} and {} share address {:#x} ({}): a runtime arg holding it is "
                    "ambiguous",
                    hit,
                    j,
                    v,
                    where());
            }
        }
        return hit;
    };

    const size_t np = desc.mesh_programs.size();
    p->rt.resize(np);
    p->crt.resize(np);
    p->cbs.resize(np);
    p->val.resize(np);
    p->cval.resize(np);
    for (size_t pi = 0; pi < np; ++pi) {
        const auto& pd = desc.mesh_programs[pi].second;
        for (uint32_t k = 0; k < pd.kernels.size(); ++k) {
            const auto& kd = pd.kernels[k];
            for (const auto& [core, args] : kd.runtime_args) {
                for (uint32_t i = 0; i < args.size(); ++i) {
                    if (const int s = value_slot_of(k, i); s >= 0) {  // (a value slot: never an io address)
                        p->val[pi].push_back(ValPatch{
                            .kernel = k,
                            .x = static_cast<uint32_t>(core.x),
                            .y = static_cast<uint32_t>(core.y),
                            .arg = i,
                            .slot = static_cast<uint32_t>(s)});
                        continue;
                    }
                    const int j =
                        io_at(args[i], [&] { return fmt::format("kernel {} core {} arg {}", k, core.str(), i); });
                    if (j >= 0) {
                        p->rt[pi].push_back(RtPatch{
                            .kernel = k,
                            .x = static_cast<uint32_t>(core.x),
                            .y = static_cast<uint32_t>(core.y),
                            .arg = i,
                            .io = static_cast<uint32_t>(j)});
                    }
                }
            }
            for (uint32_t i = 0; i < kd.common_runtime_args.size(); ++i) {
                if (const int s = value_slot_of(k, i | COMMON_ARG); s >= 0) {  // (a common value slot)
                    p->cval[pi].push_back(CommonValPatch{.kernel = k, .arg = i, .slot = static_cast<uint32_t>(s)});
                    continue;
                }
                const int j =
                    io_at(kd.common_runtime_args[i], [&] { return fmt::format("kernel {} common arg {}", k, i); });
                if (j >= 0) {
                    p->crt[pi].push_back(CommonRtPatch{.kernel = k, .arg = i, .io = static_cast<uint32_t>(j)});
                }
            }
        }
        for (uint32_t c = 0; c < pd.cbs.size(); ++c) {
            const auto& cb = pd.cbs[c];
            TT_FATAL(cb.tensor == nullptr, "prepared_program: CB {} is bound by tensor: bind it by buffer", c);
            if (cb.buffer == nullptr) {
                continue;
            }
            for (size_t j = 0; j < buf.size(); ++j) {
                if (buf[j] == cb.buffer) {
                    p->cbs[pi].push_back(CbPatch{.cb = c, .io = static_cast<uint32_t>(j)});
                    break;
                }
            }
        }
    }

    // the program cache key: generic_op's structural hash of every (range, program), salted so a generic_op launch
    // of the same descriptor keeps its own entry - and everything a cache hit does not re-apply: a hit re-applies only
    // the patches, so two descriptors of one structure but other frozen state (a caller rebuilding it after something
    // moved) must not share a cached program. Per runtime arg slot: a patched slot by the io tensor it takes (tagged:
    // never equal to a frozen value), a frozen one by its value; per core its place and arg count (generic_op's hash
    // has neither); per CB its patch's io tensor or its frozen buffer's address, and its address offset. Equal keys
    // then mean the same slots patched from the same io tensors - what override_runtime_arguments' first-slot check
    // relies on (an io tensor's slots were all written together, by a program of the same key)
    ttsl::hash::hash_t h = ttsl::hash::hash_objects_with_default_seed(std::string_view("bringup.prepared_program"));
    ttsl::hash::hash_combine(h, p->n_io);
    auto slot = [&h](bool patched, uint32_t io_or_value) {
        ttsl::hash::hash_combine(h, patched);
        ttsl::hash::hash_combine(h, io_or_value);
    };
    for (size_t pi = 0; pi < np; ++pi) {
        const auto& [range, pd] = desc.mesh_programs[pi];
        ttsl::hash::hash_combine(h, range);
        ttsl::hash::hash_combine(h, ttnn::operations::generic::compute_program_descriptor_hash(pd));
        size_t r = 0;  // (p->rt[pi] is in kernel, core, arg order: the walk below meets its slots in turn)
        for (uint32_t k = 0; k < pd.kernels.size(); ++k) {
            ttsl::hash::hash_combine(h, pd.kernels[k].runtime_args.size());
            for (const auto& [core, args] : pd.kernels[k].runtime_args) {
                ttsl::hash::hash_combine(h, core.x);
                ttsl::hash::hash_combine(h, core.y);
                ttsl::hash::hash_combine(h, args.size());
                for (uint32_t i = 0; i < args.size(); ++i) {
                    const auto& pr = r < p->rt[pi].size() ? p->rt[pi][r] : RtPatch{.kernel = ~0u};
                    const bool patched = pr.kernel == k && pr.x == core.x && pr.y == core.y && pr.arg == i;
                    const int s = value_slot_of(k, i);
                    if (s >= 0) {  // (a value slot: its marker, never its value; none without the option)
                        ttsl::hash::hash_combine(h, 2u);
                        ttsl::hash::hash_combine(h, static_cast<uint32_t>(s));
                    } else {
                        slot(patched, patched ? pr.io : args[i]);
                    }
                    r += patched;
                }
            }
            ttsl::hash::hash_combine(h, pd.kernels[k].common_runtime_args.size());
            for (uint32_t i = 0; i < pd.kernels[k].common_runtime_args.size(); ++i) {
                if (const int s = value_slot_of(k, i | COMMON_ARG); s >= 0) {  // (its marker, never its value)
                    ttsl::hash::hash_combine(h, 3u);
                    ttsl::hash::hash_combine(h, static_cast<uint32_t>(s));
                    continue;
                }
                const CommonRtPatch* cp = nullptr;
                for (const auto& c : p->crt[pi]) {
                    if (c.kernel == k && c.arg == i) {
                        cp = &c;
                        break;
                    }
                }
                slot(cp != nullptr, cp != nullptr ? cp->io : pd.kernels[k].common_runtime_args[i]);
            }
        }
        TT_FATAL(r == p->rt[pi].size(), "prepared_program: patch walk out of step ({} of {})", r, p->rt[pi].size());
        for (uint32_t c = 0; c < pd.cbs.size(); ++c) {
            const auto& cb = pd.cbs[c];
            const CbPatch* bp = nullptr;
            for (const auto& b : p->cbs[pi]) {
                if (b.cb == c) {
                    bp = &b;
                    break;
                }
            }
            slot(bp != nullptr, bp != nullptr ? bp->io : (cb.buffer != nullptr ? cb.buffer->address() : 0u));
            ttsl::hash::hash_combine(h, cb.address_offset);
        }
    }
    if (!value_slots.empty()) {
        ttsl::hash::hash_combine(h, p->n_values);
        size_t nv = 0;
        for (const auto& v : p->val) {
            nv += v.size();
        }
        for (const auto& v : p->cval) {
            nv += v.size();
        }
        TT_FATAL(nv > 0, "prepared_program: value_slots match no runtime arg");
    }
    if (!indirect.empty()) {  // (the defines / CB / appended args are in the structure above; the slot set too)
        ttsl::hash::hash_combine(h, std::string_view("indirect"));
        for (const uint32_t s : indirect) {
            ttsl::hash::hash_combine(h, s);
        }
        ttsl::hash::hash_combine(h, scalar_table);
    }
    p->hash = h;
    p->rt_of_io.assign(np, std::vector<std::vector<uint32_t>>(p->n_io));
    p->crt_of_io.assign(np, std::vector<std::vector<uint32_t>>(p->n_io));
    for (size_t pi = 0; pi < np; ++pi) {
        for (uint32_t r = 0; r < p->rt[pi].size(); ++r) {
            p->rt_of_io[pi][p->rt[pi][r].io].push_back(r);
        }
        for (uint32_t r = 0; r < p->crt[pi].size(); ++r) {
            p->crt_of_io[pi][p->crt[pi][r].io].push_back(r);
        }
    }
    p->desc = std::move(desc);
    return p;
}

Tensor run(
    const std::shared_ptr<const Prepared>& prepared,
    const std::vector<Tensor>& io_tensors,
    const std::vector<uint32_t>& values,
    const std::vector<std::pair<uint32_t, uint32_t>>& affine) {
    TT_FATAL(prepared != nullptr, "prepared_program: no prepared program");
    TT_FATAL(!io_tensors.empty(), "prepared_program: io_tensors must hold at least the output (last)");
    TT_FATAL(
        values.size() == prepared->n_values,
        "prepared_program: {} values, prepared with {} value slots",
        values.size(),
        prepared->n_values);
    const auto& ind = prepared->indirect;
    TT_FATAL(
        affine.empty() || affine.size() == ind.size(),
        "prepared_program: {} (mul, add) pairs, prepared with {} indirect slots",
        affine.size(),
        ind.size());
    // the run's values + the internal (mul, add) slots of the indirect option (n_values + 2 j, + 1)
    std::vector<uint32_t> all = values;
    all.reserve(values.size() + 2 * ind.size());
    for (size_t j = 0; j < ind.size(); ++j) {
        const uint32_t spec = values[ind[j]];
        TT_FATAL(
            (spec & 0xFFFFu) < TABLE_WORDS && (spec >> 16) < 32,
            "prepared_program: indirect slot {}: word spec {:#x} (word {} of {}, shift {})",
            ind[j],
            spec,
            spec & 0xFFFFu,
            TABLE_WORDS,
            spec >> 16);
        all.push_back(affine.empty() ? 1u : affine[j].first);
        all.push_back(affine.empty() ? 0u : affine[j].second);
    }
    using Op = PreparedProgramDeviceOperation;
    const Op::operation_attributes_t attributes{.prepared = prepared, .values = std::move(all)};
    const Op::tensor_args_t tensor_args{.io_tensors = io_tensors, .output_tensor = io_tensors.back()};
    return ttnn::device_operation::launch<Op>(attributes, tensor_args);
}

}  // namespace ttnn::operations::bringup::prepared_program
