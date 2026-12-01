// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/utils/arg_value.hpp>
#include <tt-metalium/workload/utils/group.hpp>

namespace tt::tt_metal {

// ============================================================================
//  ArgSchema (PROTOTYPE)
// ============================================================================
//
// A compile-time list of scalar kernel argument names. It is the single source of the names'
// order, which is both the order the kernel's generated header lays the args out in and the
// order of a flat row (see KernelRunArgs::flat_rta_values / flat_crta_values).
//
//   constexpr ArgSchema<"num_pages", "start_id"> kDmRtas{};
//
//   KernelSpec reader{..., .runtime_arg_schema = {.runtime_arg_names = kDmRtas.names()}};
//
//   KernelRunArgs kra{.kernel = READER};
//   kDmRtas.reserve_rows(kra, num_cores);
//   for (...) {
//       kDmRtas.add_row(kra, core, num_pages, start_id);  // argument count checked at compile time
//   }
//
//   kDmRtas.slot<"start_id">()  // == 1, at compile time; a misspelled name does not compile
//
// Only scalar args are covered: a kernel with array args fills its flat rows by hand.
// ============================================================================

template <std::size_t N>
struct ArgName {
    char chars[N]{};
    consteval ArgName(const char (&str)[N]) { std::copy_n(str, N, chars); }
    constexpr std::string_view view() const { return {chars, N - 1}; }
};

template <ArgName... Names>
struct ArgSchema {
    static constexpr std::size_t size = sizeof...(Names);

    // The names in schema order, for RuntimeArgSchema::runtime_arg_names / common_runtime_arg_names.
    static Group<std::string> names() { return {std::string(Names.view())...}; }

    // The slot (row position) of `Name`. A name not in the schema is a compile error.
    template <ArgName Name>
    static consteval std::size_t slot() {
        constexpr std::array<std::string_view, size> all{Names.view()...};
        for (std::size_t i = 0; i < size; ++i) {
            if (all[i] == Name.view()) {
                return i;
            }
        }
        throw "ArgSchema::slot: name is not in the schema";  // not a constant expression: compile error
    }

    // Reserves room for `num_rows` per-node rows.
    static void reserve_rows(KernelRunArgs& kra, std::size_t num_rows) {
        kra.flat_rta_nodes.reserve(num_rows);
        kra.flat_rta_values.reserve(num_rows * size);
    }

    // Appends one node's per-node args, in schema order. Values convert as ArgValue does.
    template <typename... Values>
        requires(sizeof...(Values) == size)
    static void add_row(KernelRunArgs& kra, const NodeCoord& node, const Values&... values) {
        kra.flat_rta_nodes.push_back(node);
        (kra.flat_rta_values.push_back(ArgValue(values).to_uint32()), ...);
    }

    // Sets the kernel's common args, in schema order. Values convert as ArgValue does.
    template <typename... Values>
        requires(sizeof...(Values) == size)
    static void set_common(KernelRunArgs& kra, const Values&... values) {
        kra.flat_crta_values = {ArgValue(values).to_uint32()...};
    }
};

}  // namespace tt::tt_metal
