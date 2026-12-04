// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One program for many chips (deepseek_v41_flash_d_p OP.1, FABRIC_PROGRAMS=mesh).
//
// The ds41 fabric ops (gather_engine ENGINE, chunk_program OWNED_SEND / DERIVE, layer_send) build one program per chip
// whose descriptors differ only in runtime-arg values (the chip index, each port's peer, the fabric connection's
// words). The host then pays its per-program dispatch 32 times a call (DS41-497). `build_chip_programs` merges the
// per-chip descriptors into as few rectangles of the mesh as merge (main's ttnn::merge_per_device_program_descriptors:
// the differing words become per-device runtime args of one program), and keeps the op's per-call patch slots on the
// merged program:
// - a rectangle merges only when every chip's slot list is the same (kernel, core, index, source) and no slot lies in a
//   per-device field (a slot is the same word on every chip: an io address or a per-call value);
// - chips whose programs differ in structure (a define, a core set: e.g. layer_send GLUED's first / last chip) stay in
//   their own rectangles, at worst one per chip (today's workload);
// - kernels and every core's args are unchanged: each chip runs the bytes it ran as its own program.
// Header-only (each op's library includes it; no shared target, the MoE's moe_block/common untouched).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <ttnn/per_device_program_merge.hpp>

namespace ttnn::operations::bringup::ds41::mesh_program {

// One chip's program as the op built it, with the slots its cache hits rewrite.
template <class Slot>
struct ChipProgram {
    tt::tt_metal::distributed::MeshCoordinate coord;
    tt::tt_metal::ProgramDescriptor descriptor;
    std::vector<Slot> slots;
};

// One program of the workload: its rectangle, descriptor (the first chip's, merged), per-device fields and slots.
template <class Slot>
struct RangeProgram {
    tt::tt_metal::distributed::MeshCoordinateRange range;
    tt::tt_metal::ProgramDescriptor descriptor;
    std::vector<ttnn::PerDeviceRuntimeArgsField> per_device_runtime_args;
    std::vector<Slot> slots;
};

// Build statistics a op name: [builds, chips, programs, builds with merge requested] (cache misses only: the
// op tests and the report read them through ttnn.bringup.ds41.mesh_program_stats; one copy in _ttnncpp.so).
inline std::mutex stats_mutex;
inline std::map<std::string, std::array<uint64_t, 4>> stats;

inline std::map<std::string, std::array<uint64_t, 4>> stats_snapshot() {
    std::lock_guard<std::mutex> lock(stats_mutex);
    return stats;
}

namespace detail {

inline void record(const char* op, size_t chips, size_t programs, bool merge) {
    std::lock_guard<std::mutex> lock(stats_mutex);
    auto& s = stats[op];
    s[0] += 1;
    s[1] += chips;
    s[2] += programs;
    s[3] += merge ? 1 : 0;
}

template <class Slot>
bool same_slots(const std::vector<Slot>& a, const std::vector<Slot>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const Slot& x = a[i];
        const Slot& y = b[i];
        if (x.kernel != y.kernel || x.index != y.index || x.src != y.src || x.common != y.common ||
            (!x.common && x.core != y.core)) {
            return false;
        }
    }
    return true;
}

template <class Slot>
bool slot_in_field(const Slot& s, const ttnn::PerDeviceRuntimeArgsField& f) {
    if (f.kernel_index != s.kernel || f.core.has_value() == s.common) {
        return false;
    }
    if (!s.common && *f.core != s.core) {
        return false;
    }
    return s.index >= f.first_word && s.index < f.first_word + f.num_words;
}

// The merge of chips [r0, r1] x [c0, c1] (nullopt: they do not merge).
template <class Slot>
std::optional<RangeProgram<Slot>> try_merge(
    tt::tt_metal::distributed::MeshDevice& mesh,
    const std::vector<ChipProgram<Slot>>& chips,
    const std::vector<std::vector<int>>& at,
    uint32_t r0,
    uint32_t c0,
    uint32_t r1,
    uint32_t c1) {
    using tt::tt_metal::distributed::MeshCoordinate;
    const tt::tt_metal::distributed::MeshCoordinateRange range{MeshCoordinate(r0, c0), MeshCoordinate(r1, c1)};
    const auto& first = chips[at[r0][c0]];
    if (r0 == r1 && c0 == c1) {
        return RangeProgram<Slot>{range, first.descriptor, {}, first.slots};
    }
    if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh, range)) {
        return std::nullopt;
    }
    std::vector<tt::tt_metal::ProgramDescriptor> in_order;
    in_order.reserve(range.shape().mesh_size());
    for (const auto& c : range) {  // (row-major: the range's iteration order, as the merge wants)
        const int i = at[c[0]][c[1]];
        if (i < 0 || !same_slots(chips[i].slots, first.slots)) {
            return std::nullopt;
        }
        in_order.push_back(chips[i].descriptor);
    }
    auto merged = ttnn::merge_per_device_program_descriptors(in_order);
    if (!merged.has_value()) {
        return std::nullopt;
    }
    for (const auto& f : merged->per_device_runtime_args) {
        for (const auto& s : first.slots) {
            if (slot_in_field(s, f)) {
                return std::nullopt;  // a per-call word that differs by chip: the cache hit could not patch it
            }
        }
    }
    return RangeProgram<Slot>{
        range, std::move(merged->descriptor), std::move(merged->per_device_runtime_args), first.slots};
}

}  // namespace detail

// The chips' programs as rectangles of the mesh (`rows` x `cols`, every chip one ChipProgram): with `merge`, each
// rectangle as large as merges (greedy, row-major: widest along the row, then down); without, a program per chip
// (unchanged). `op` names the op in the build statistics.
template <class Slot>
std::vector<RangeProgram<Slot>> chip_rectangles(
    tt::tt_metal::distributed::MeshDevice& mesh,
    std::vector<ChipProgram<Slot>> chips,
    uint32_t rows,
    uint32_t cols,
    bool merge,
    const char* op) {
    std::vector<RangeProgram<Slot>> out;
    const size_t n = chips.size();
    if (!merge) {
        out.reserve(chips.size());
        for (auto& c : chips) {
            out.push_back(RangeProgram<Slot>{
                tt::tt_metal::distributed::MeshCoordinateRange(c.coord),
                std::move(c.descriptor),
                {},
                std::move(c.slots)});
        }
        detail::record(op, n, out.size(), false);
        return out;
    }
    TT_FATAL(chips.size() == rows * cols, "mesh_program: {} chip programs for a {}x{} mesh", chips.size(), rows, cols);
    std::vector<std::vector<int>> at(rows, std::vector<int>(cols, -1));
    for (size_t i = 0; i < chips.size(); ++i) {
        const auto& c = chips[i].coord;
        TT_FATAL(
            c.dims() == 2 && c[0] < rows && c[1] < cols, "mesh_program: a chip outside the {}x{} mesh", rows, cols);
        at[c[0]][c[1]] = static_cast<int>(i);
    }
    // the whole mesh first (the common case: a torus, every chip alike)
    if (auto all = detail::try_merge(mesh, chips, at, 0, 0, rows - 1, cols - 1)) {
        out.push_back(std::move(*all));
        detail::record(op, n, 1, true);
        return out;
    }
    std::vector<std::vector<bool>> taken(rows, std::vector<bool>(cols, false));
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            if (taken[r][c]) {
                continue;
            }
            auto best = detail::try_merge(mesh, chips, at, r, c, r, c);
            uint32_t c1 = c;
            while (c1 + 1 < cols && !taken[r][c1 + 1]) {
                auto m = detail::try_merge(mesh, chips, at, r, c, r, c1 + 1);
                if (!m) {
                    break;
                }
                best = std::move(m);
                ++c1;
            }
            uint32_t r1 = r;
            while (r1 + 1 < rows) {
                bool free = true;
                for (uint32_t cc = c; cc <= c1; ++cc) {
                    free = free && !taken[r1 + 1][cc];
                }
                if (!free) {
                    break;
                }
                auto m = detail::try_merge(mesh, chips, at, r, c, r1 + 1, c1);
                if (!m) {
                    break;
                }
                best = std::move(m);
                ++r1;
            }
            for (uint32_t rr = r; rr <= r1; ++rr) {
                for (uint32_t cc = c; cc <= c1; ++cc) {
                    taken[rr][cc] = true;
                }
            }
            out.push_back(std::move(*best));
        }
    }
    log_debug(tt::LogOp, "{}: {} chips in {} mesh programs", op, n, out.size());
    detail::record(op, n, out.size(), true);
    return out;
}

// Adds `p` to `workload` (built from its descriptor) with its per-device runtime args; returns the program (owned by
// the workload) so the caller can take its slots' RuntimeArgsData.
template <class Slot>
tt::tt_metal::Program& add_range_program(
    tt::tt_metal::distributed::MeshWorkload& workload, const RangeProgram<Slot>& p) {
    workload.add_program(p.range, tt::tt_metal::Program(p.descriptor));
    if (!p.per_device_runtime_args.empty()) {
        ttnn::apply_per_device_runtime_args(workload, p.range, p.per_device_runtime_args);
    }
    return workload.get_programs().at(p.range);
}

}  // namespace ttnn::operations::bringup::ds41::mesh_program
