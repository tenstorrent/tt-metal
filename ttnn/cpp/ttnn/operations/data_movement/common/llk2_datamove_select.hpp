// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// LLK 2.0 (regen run wan22_t2v_qb2-20261211-2106): compute-kernel selection for the small data-movement kernels
// (tilize, untilize, typecast, transpose) behind the LLK 2.0 switch.
//
// Each op stores llk2::Switch in its operation_attributes at launch; its program factories call select_compute_kernels
// on the ProgramSpec they build, just before returning it. For every compute KernelSpec whose source is one of the
// 1.0 kernels below, and whose form (formats, Dest mode, unpack mode, defines, sizes) the 2.0 twin implements, the
// source is swapped for the twin under tt_metal/tt-llk/llk2/kernels/ and LLK2_DEST_FP32, LLK2_MATH_FIDELITY and
// LLK2_SRC_UNPACK_TO_DEST are added. CBs, readers, writers, compile-time and runtime args stay as they are. A form the
// twin does not implement keeps the 1.0 kernel, and the detection hook then prints LLK2_SWITCH_MISS for it.
//
// The kernels.json id that TT_LLK2_KEEP_1_0 matches is recomputed here from the 1.0 KernelSpec as Metal 2.0 lowers it
// (kernel_lowering.cpp: named args only, defines, the ComputeHardwareConfig fields). The unpack-to-Dest entries are
// indexed by DFB device slot, recomputed as Metal 2.0 assigns it (dfb_device_slots: per core set, in ProgramSpec
// order, so a cliff core group's DFBs start again at slot 0). TT_LLK2_DATAMOVE_DEBUG=1 prints each decision (id,
// form, 1.0 or 2.0) once per process.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/llk2_switch.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace ttnn::operations::llk2_datamove {

namespace detail {

enum class Kind { Tilize, Untilize, Typecast, TransposeWh, TransposeXwRm };

struct Port {
    std::string_view source_1_0;  // relative to the tt-metal root, as the factories give it
    std::string_view source_2_0;
    Kind kind;
    std::string_view in;  // binding accessor names
    std::string_view out;
};

inline constexpr Port kPorts[] = {
    {"ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp",
     "tt_metal/tt-llk/llk2/kernels/tilize_metal2.cpp",
     Kind::Tilize,
     "in",
     "out"},
    {"ttnn/cpp/ttnn/operations/data_movement/tilize/device/kernels/compute/tilize_wh.cpp",
     "tt_metal/tt-llk/llk2/kernels/tilize_wh.cpp",
     Kind::Tilize,
     "in",
     "out"},
    {"ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_metal2.cpp",
     "tt_metal/tt-llk/llk2/kernels/untilize_metal2.cpp",
     Kind::Untilize,
     "src",
     "out"},
    {"ttnn/cpp/ttnn/operations/data_movement/untilize/device/kernels/compute/untilize_wh_metal2.cpp",
     "tt_metal/tt-llk/llk2/kernels/untilize_wh_metal2.cpp",
     Kind::Untilize,
     "src",
     "out"},
    {"ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/compute/eltwise_typecast.cpp",
     "tt_metal/tt-llk/llk2/kernels/eltwise_typecast.cpp",
     Kind::Typecast,
     "in",
     "out"},
    {"ttnn/cpp/ttnn/kernel/compute/transpose_wh_metal2.cpp",
     "tt_metal/tt-llk/llk2/kernels/transpose_wh_metal2.cpp",
     Kind::TransposeWh,
     "in",
     "out"},
    {"ttnn/cpp/ttnn/operations/data_movement/transpose/device/kernels/compute/transpose_wh_metal2.cpp",
     "tt_metal/tt-llk/llk2/kernels/transpose_wh_metal2_rta.cpp",
     Kind::TransposeWh,
     "cb_in",
     "cb_out"},
    {"ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/compute/transpose_xw_rm_single_tile_size.cpp",
     "tt_metal/tt-llk/llk2/kernels/transpose_xw_rm_single_tile_size.cpp",
     Kind::TransposeXwRm,
     "cb_in",
     "cb_out"},
};

inline std::string normalized(std::string s) {
    while (s.starts_with("./")) {
        s.erase(0, 2);
    }
    return s;
}

inline const Port* find_port(std::string_view source) {
    for (const auto& p : kPorts) {
        if (source == p.source_1_0) {
            return &p;
        }
    }
    return nullptr;
}

inline bool debug_on() {
    const char* v = std::getenv("TT_LLK2_DATAMOVE_DEBUG");
    return v != nullptr && v[0] == '1';
}

inline void debug_once(const std::string& line) {
    static std::mutex m;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(m);
    if (seen.insert(line).second) {
        std::fprintf(stderr, "%s\n", line.c_str());
        std::fflush(stderr);
    }
}

inline bool is_float16_b(tt::DataFormat f) { return f == tt::DataFormat::Float16_b; }
inline bool is_float32(tt::DataFormat f) { return f == tt::DataFormat::Float32; }

// What the 2.0 twin needs to know about one 1.0 kernel's form, and whether it implements it.
struct Form {
    std::optional<tt::DataFormat> in, out, mid;  // mid: transpose_xw's cb_tilize
    bool dest_fp32 = false;
    bool full_sync = false;
    bool in_unpack_to_dest = false;
    bool tiles_32x32 = true;
    std::map<std::string, std::string> defines;
    std::map<std::string, uint32_t> named;
};

inline uint32_t named_or(const Form& f, const std::string& k, uint32_t def) {
    auto it = f.named.find(k);
    return it == f.named.end() ? def : it->second;
}

// Empty when the 2.0 twin implements the form, else why not.
inline std::string unsupported(const Port& p, const Form& f) {
    if (f.full_sync) {
        return "full Dest sync";
    }
    if (!f.tiles_32x32) {
        return "tile shape not 32x32";
    }
    if (!f.in || !f.out) {
        return "buffer formats unknown";
    }
    const tt::DataFormat in = *f.in;
    const tt::DataFormat out = *f.out;
    switch (p.kind) {
        case Kind::Tilize: {
            if (!f.defines.empty()) {
                return "defines (OUT_SELF_LOOP)";
            }
            const uint32_t w = named_or(f, "per_core_block_tile_cnt", named_or(f, "block_size_row", 0));
            if (in != out) {
                return "in/out formats differ";
            }
            if (is_float16_b(in) && !f.dest_fp32 && !f.in_unpack_to_dest && w > 0 && w < 256) {
                return {};
            }
            if (is_float32(in) && f.dest_fp32 && f.in_unpack_to_dest) {
                return {};
            }
            return "format / Dest mode / unpack mode not ported";
        }
        case Kind::Untilize: {
            if (!f.defines.empty()) {
                return "defines";
            }
            if (in != out) {
                return "in/out formats differ";
            }
            if (is_float16_b(in) && !f.dest_fp32 && !f.in_unpack_to_dest) {
                return {};
            }
            if (is_float32(in) && f.dest_fp32 && f.in_unpack_to_dest) {
                return {};
            }
            return "format / Dest mode / unpack mode not ported";
        }
        case Kind::Typecast: {
            if (!f.defines.empty()) {
                return "defines (OUT_SELF_LOOP)";
            }
            if (!f.dest_fp32) {
                return "16-bit Dest";
            }
            const uint32_t a = named_or(f, "in_data_format", 0xffff);
            const uint32_t b = named_or(f, "out_data_format", 0xffff);
            if (a != static_cast<uint32_t>(in) || b != static_cast<uint32_t>(out)) {
                return "format args differ from the buffer formats";
            }
            if (is_float32(in) && is_float16_b(out) && f.in_unpack_to_dest) {
                return {};
            }
            if (is_float16_b(in) && is_float32(out)) {
                return {};
            }
            if (is_float16_b(in) && out == tt::DataFormat::UInt8) {
                return {};
            }
            return "format pair not ported";
        }
        case Kind::TransposeWh: {
            if (!f.defines.empty()) {
                return "defines";
            }
            if (in != out || f.dest_fp32 || f.in_unpack_to_dest) {
                return "format / Dest mode not ported";
            }
            if (is_float16_b(in) || in == tt::DataFormat::UInt16) {
                return {};
            }
            return "format not ported";
        }
        case Kind::TransposeXwRm: {
            if (!f.defines.empty()) {
                return "defines";
            }
            if (named_or(f, "x_block_size", 0) != 32 || named_or(f, "w_block_size", 0) != 32) {
                return "block sizes other than 32";
            }
            if (!f.mid || *f.mid != in || in != out || f.dest_fp32 || f.in_unpack_to_dest) {
                return "format / Dest mode not ported";
            }
            // UInt16 only: the traced and tested form (the factory carries bf16 as UInt16 on Blackhole). A Float16_b
            // pack-untilize from Dest is untested, so it keeps 1.0.
            if (in == tt::DataFormat::UInt16) {
                return {};
            }
            return "format not ported";
        }
    }
    return "unknown kind";
}

inline std::string debug_line(
    std::string_view op, const std::string& id, std::string_view source, bool selected, const std::string& why) {
    std::string s = "LLK2_DATAMOVE op=";
    s += op;
    s += " id=";
    s += id;
    s += " src=";
    s += source;
    s += selected ? " -> 2.0" : (" -> 1.0 (" + why + ")");
    return s;
}

// The device slot of each DFB, as Metal 2.0 assigns it (collect_metadata.cpp DeriveNodeSets, ProgramImpl::
// assign_dfb_device_slot): in ProgramSpec order, each DFB takes the lowest slot no earlier DFB on an overlapping core
// set holds; a DFB's core set is the union of the target nodes of the kernels bound to it.
inline std::map<std::string, uint32_t> dfb_device_slots(const tt::tt_metal::ProgramSpec& spec) {
    using namespace tt::tt_metal;
    auto to_set = [](const Nodes& n) {
        return std::visit(
            [](const auto& v) -> CoreRangeSet {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, CoreRangeSet>) {
                    return v;
                } else if constexpr (std::is_same_v<T, CoreRange>) {
                    return CoreRangeSet(v);
                } else {
                    return CoreRangeSet(CoreRange(v, v));
                }
            },
            n);
    };
    std::map<std::string, CoreRangeSet> kernel_nodes;
    for (const auto& wu : spec.work_units) {
        const CoreRangeSet nodes = to_set(wu.target_nodes);
        for (const auto& k : wu.kernels) {
            auto [it, fresh] = kernel_nodes.try_emplace(k.get(), nodes);
            if (!fresh) {
                it->second = it->second.merge(nodes);
            }
        }
    }
    std::vector<std::pair<CoreRangeSet, uint32_t>> placed;
    std::map<std::string, uint32_t> slots;
    for (const auto& d : spec.dataflow_buffers) {
        CoreRangeSet cores;
        for (const auto& k : spec.kernels) {
            for (const auto& b : k.dfb_bindings) {
                if (b.dfb_spec_name == d.unique_id) {
                    if (const auto it = kernel_nodes.find(k.unique_id.get()); it != kernel_nodes.end()) {
                        cores = cores.merge(it->second);
                    }
                }
            }
        }
        uint64_t used = 0;
        for (const auto& [c, s] : placed) {
            if (c.intersects(cores)) {
                used |= uint64_t(1) << s;
            }
        }
        const uint32_t slot = static_cast<uint32_t>(__builtin_ctzll(~used));
        placed.emplace_back(cores, slot);
        slots.emplace(d.unique_id.get(), slot);
    }
    return slots;
}

}  // namespace detail

// Metal 2.0 factories: swap the compute sources of the ported kernels in spec (see the file comment).
inline void select_compute_kernels(
    tt::tt_metal::ProgramSpec& spec,
    std::string_view op_type_name,
    const tt::tt_metal::experimental::llk2::Switch& sw,
    tt::ARCH arch) {
    using namespace tt::tt_metal;
    if (!sw.on) {
        return;
    }
    for (auto& kernel : spec.kernels) {
        if (!kernel.is_compute_kernel()) {
            continue;
        }
        const auto* path = std::get_if<std::filesystem::path>(&kernel.source);
        if (path == nullptr) {
            continue;
        }
        const std::string source = detail::normalized(path->string());
        const detail::Port* port = detail::find_port(source);
        if (port == nullptr) {
            continue;
        }
        const auto& hw = std::get<ComputeHardwareConfig>(kernel.hw_config);

        // The DFBs bound by accessor name, and their device-slot order (position in the spec).
        auto dfb_of = [&](std::string_view accessor) -> const DataflowBufferSpec* {
            for (const auto& b : kernel.dfb_bindings) {
                if (b.accessor_name == accessor) {
                    for (const auto& d : spec.dataflow_buffers) {
                        if (d.unique_id == b.dfb_spec_name) {
                            return &d;
                        }
                    }
                }
            }
            return nullptr;
        };
        const auto slots = detail::dfb_device_slots(spec);
        auto slot_of = [&](const DFBSpecName& name) -> std::optional<uint32_t> {
            const auto it = slots.find(name.get());
            return it == slots.end() ? std::nullopt : std::optional<uint32_t>(it->second);
        };

        detail::Form form;
        const DataflowBufferSpec* in = dfb_of(port->in);
        const DataflowBufferSpec* out = dfb_of(port->out);
        const DataflowBufferSpec* mid = port->kind == detail::Kind::TransposeXwRm ? dfb_of("cb_tilize") : nullptr;
        if (in != nullptr) {
            form.in = in->data_format_metadata;
        }
        if (out != nullptr) {
            form.out = out->data_format_metadata;
        }
        if (mid != nullptr) {
            form.mid = mid->data_format_metadata;
        }
        for (const DataflowBufferSpec* d : {in, out, mid}) {
            if (d != nullptr && d->tile_format_metadata.has_value()) {
                const auto t = d->tile_format_metadata->get_tile_shape();
                form.tiles_32x32 &= (t[0] == 32 && t[1] == 32);
            }
        }
        form.dest_fp32 = hw.enable_32_bit_dest;
        form.full_sync = !hw.double_buffer_dest;
        for (const auto& [name, mode] : hw.unpack_modes) {
            if (in != nullptr && name == in->unique_id && mode == UnpackMode::UnpackToDest) {
                form.in_unpack_to_dest = true;
            }
        }
        form.defines = std::map<std::string, std::string>(
            kernel.compiler_options.defines.begin(), kernel.compiler_options.defines.end());
        for (const auto& [k, v] : kernel.compile_time_args) {
            form.named.emplace(k, v.to_uint32());
        }

        // The 1.0 kernel's kernels.json id, from its ComputeConfig as kernel_lowering.cpp makes it.
        ComputeConfig config{
            .math_fidelity = hw.fpu_math_fidelity,
            .fp32_dest_acc_en = hw.enable_32_bit_dest,
            .dst_full_sync_en = !hw.double_buffer_dest,
            .bfp8_pack_precise =
                hw.config_1xx.has_value() && hw.config_1xx->bfp_pack_precision_mode == Precision::Precise,
            .math_approx_mode = (hw.sfpu_precision_mode == Precision::Approximate),
            .defines = form.defines,
        };
        for (const auto& [name, mode] : hw.unpack_modes) {
            if (mode != UnpackMode::UnpackToDest) {
                continue;
            }
            if (const auto slot = slot_of(name)) {
                if (config.unpack_to_dest_mode.size() <= *slot) {
                    config.unpack_to_dest_mode.resize(*slot + 1, UnpackToDestMode::Default);
                }
                config.unpack_to_dest_mode[*slot] = UnpackToDestMode::UnpackToDestFp32;
            }
        }
        for (const auto& [k, v] : form.named) {
            config.named_compile_args.emplace(k, v);
        }
        const std::string id = tt::tt_metal::experimental::llk2::kernel_id(op_type_name, source, config);

        std::string why = arch == tt::ARCH::BLACKHOLE ? detail::unsupported(*port, form) : "not Blackhole";
        if (why.empty() && !sw.use_llk2(id)) {
            why = "TT_LLK2_KEEP_1_0";
        }
        const bool selected = why.empty();
        if (detail::debug_on()) {
            detail::debug_once(detail::debug_line(op_type_name, id, source, selected, why));
        }
        if (!selected) {
            continue;
        }
        kernel.source = std::filesystem::path(std::string(port->source_2_0));
        kernel.compiler_options.defines["LLK2_DEST_FP32"] = hw.enable_32_bit_dest ? "1" : "0";
        kernel.compiler_options.defines["LLK2_MATH_FIDELITY"] = std::to_string(static_cast<int>(hw.fpu_math_fidelity));
        kernel.compiler_options.defines["LLK2_SRC_UNPACK_TO_DEST"] = form.in_unpack_to_dest ? "1" : "0";
    }
}

// ProgramDescriptor factories (the untilize codegen op): the same for one compute KernelDescriptor, whose CB formats
// the factory passes in (a descriptor kernel has no binding token). The 2.0 twin also gets them as named args
// in_format / out_format.
inline void select_compute_kernel(
    tt::tt_metal::KernelDescriptor& kernel,
    std::string_view op_type_name,
    const tt::tt_metal::experimental::llk2::Switch& sw,
    tt::ARCH arch,
    tt::DataFormat in_format,
    tt::DataFormat out_format) {
    using namespace tt::tt_metal;
    if (!sw.on || kernel.source_type != KernelDescriptor::SourceType::FILE_PATH) {
        return;
    }
    constexpr std::string_view source_1_0 =
        "ttnn/cpp/ttnn/operations/data_movement/untilize/codegen/kernels/compute_untilize.cpp";
    constexpr std::string_view source_2_0 = "tt_metal/tt-llk/llk2/kernels/compute_untilize.cpp";
    const std::string source = detail::normalized(kernel.kernel_source);
    if (source != source_1_0) {
        return;
    }
    const auto* cfg = std::get_if<ComputeConfigDescriptor>(&kernel.config);
    if (cfg == nullptr) {
        return;
    }
    const std::string id = tt::tt_metal::experimental::llk2::kernel_id(op_type_name, kernel);
    std::string why;
    const bool u2d = !cfg->unpack_to_dest_mode.empty() &&
                     std::any_of(cfg->unpack_to_dest_mode.begin(), cfg->unpack_to_dest_mode.end(), [](auto m) {
                         return m != UnpackToDestMode::Default;
                     });
    if (arch != tt::ARCH::BLACKHOLE) {
        why = "not Blackhole";
    } else if (cfg->dst_full_sync_en) {
        why = "full Dest sync";
    } else if (!kernel.defines.empty()) {
        why = "defines";
    } else if (kernel.compile_time_args.size() != 5) {
        why = "compile-time args";
    } else if (!(in_format == tt::DataFormat::Float16_b && out_format == tt::DataFormat::Float16_b &&
                 !cfg->fp32_dest_acc_en && !u2d)) {
        why = "format / Dest mode not ported";
    } else if (!sw.use_llk2(id)) {
        why = "TT_LLK2_KEEP_1_0";
    }
    const bool selected = why.empty();
    if (detail::debug_on()) {
        detail::debug_once(detail::debug_line(op_type_name, id, source, selected, why));
    }
    if (!selected) {
        return;
    }
    kernel.kernel_source = std::string(source_2_0);
    kernel.defines.emplace_back("LLK2_DEST_FP32", cfg->fp32_dest_acc_en ? "1" : "0");
    kernel.defines.emplace_back("LLK2_MATH_FIDELITY", std::to_string(static_cast<int>(cfg->math_fidelity)));
    kernel.defines.emplace_back("LLK2_SRC_UNPACK_TO_DEST", "0");
    kernel.named_compile_time_args.emplace_back("in_format", static_cast<uint32_t>(in_format));
    kernel.named_compile_time_args.emplace_back("out_format", static_cast<uint32_t>(out_format));
}

// The same for every compute kernel of a ProgramDescriptor, with the CB formats read from desc.cbs (compute_untilize's
// compile-time args 2 and 3 are its input and output CB ids).
inline void select_compute_kernels(
    tt::tt_metal::ProgramDescriptor& desc,
    std::string_view op_type_name,
    const tt::tt_metal::experimental::llk2::Switch& sw,
    tt::ARCH arch) {
    using namespace tt::tt_metal;
    if (!sw.on) {
        return;
    }
    auto cb_format = [&](uint32_t cb) -> std::optional<tt::DataFormat> {
        for (const auto& c : desc.cbs) {
            for (const auto& f : c.format_descriptors) {
                if (f.buffer_index == cb) {
                    return f.data_format;
                }
            }
        }
        return std::nullopt;
    };
    for (auto& kernel : desc.kernels) {
        if (!std::holds_alternative<ComputeConfigDescriptor>(kernel.config) || kernel.compile_time_args.size() < 4) {
            continue;
        }
        const auto in = cb_format(kernel.compile_time_args[2]);
        const auto out = cb_format(kernel.compile_time_args[3]);
        if (in && out) {
            select_compute_kernel(kernel, op_type_name, sw, arch, *in, *out);
        }
    }
}

}  // namespace ttnn::operations::llk2_datamove
