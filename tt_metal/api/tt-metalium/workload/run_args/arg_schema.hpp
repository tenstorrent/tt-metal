// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/run_args/kernel_args.hpp>
#include <tt-metalium/workload/specification/arg_type.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/utils/group.hpp>

namespace tt::tt_metal {

// ============================================================================
//  ArgSchema (PROTOTYPE): a compile-time arg schema
// ============================================================================
//
// For hand-written ops: the names and types of a kernel's scalar args, fixed in code. It fills the
// KernelSpec's schema, and yields arg IDs as compile-time constants, so a misspelled name or a wrong
// type does not compile.
//
//   constexpr ArgSchema<Rta<"num_pages", uint32_t>, Rta<"start_id", uint32_t>, Crta<"eps", float>> kReaderArgs{};
//
//   KernelSpec reader{..., .runtime_arg_schema = kReaderArgs.schema()};
//
//   KernelArgs args(kReaderArgs.layout(), nodes);
//   args.set(core, kReaderArgs.rta<"num_pages">(), n);        // the offset is a compile-time constant
//   kReaderArgs.set_node(args, core, n, start);                // every per-node arg of one node, in order
//   args.set(kReaderArgs.crta<"eps">(), 1e-5f);
//
// An ArgSchema with no Crta entries leaves the kernel's common args to the name-keyed path (and vice
// versa), so a kernel whose common args vary at run time can still use compile-time per-node IDs.
// Array args are not covered: build those layouts at run time with ArgLayout.
// ============================================================================

template <std::size_t N>
struct ArgName {
    char chars[N]{};
    consteval ArgName(const char (&str)[N]) { std::copy_n(str, N, chars); }
    constexpr std::string_view view() const { return {chars, N - 1}; }
};

namespace detail {
template <ArgName Name, typename T, bool Common>
struct ArgEntry {
    static_assert(is_arg_type_v<T>, "Unsupported argument type");
    static constexpr auto name = Name;
    using type = T;
    static constexpr bool common = Common;
    static constexpr uint32_t words = arg_type_words(arg_type_of<T>());
};
// Word offsets of a section's scalars, in order: the same placement as ArgLayout::lay_out_section.
template <typename Tuple>
consteval auto section_offsets() {
    return []<std::size_t... I>(std::index_sequence<I...>) {
        std::array<uint32_t, sizeof...(I)> offsets{};
        uint32_t word = 0;
        ((offsets[I] = word, word += std::tuple_element_t<I, Tuple>::words), ...);
        return offsets;
    }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
}

// Index of the entry called `Name` in a section, or the section's size if there is none.
template <typename Tuple, ArgName Name>
consteval std::size_t section_index_of() {
    return []<std::size_t... I>(std::index_sequence<I...>) {
        std::size_t index = sizeof...(I);
        ((std::tuple_element_t<I, Tuple>::name.view() == Name.view() ? (index = I, 0) : 0), ...);
        return index;
    }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
}
}  // namespace detail

// A per-node (runtime) scalar arg, and a common runtime scalar arg.
template <ArgName Name, typename T>
using Rta = detail::ArgEntry<Name, T, false>;
template <ArgName Name, typename T>
using Crta = detail::ArgEntry<Name, T, true>;

template <typename... Entries>
struct ArgSchema {
private:
    template <bool Common>
    using section_entries = decltype(std::tuple_cat(
        std::declval<std::conditional_t<Entries::common == Common, std::tuple<Entries>, std::tuple<>>>()...));
    using rta_entries = section_entries<false>;
    using crta_entries = section_entries<true>;

    template <typename Tuple>
    static constexpr std::size_t count = std::tuple_size_v<Tuple>;

    static constexpr auto rta_offsets = detail::section_offsets<rta_entries>();
    static constexpr auto crta_offsets = detail::section_offsets<crta_entries>();

    template <typename Tuple>
    static Group<std::string> names_of() {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            return Group<std::string>{std::string(std::tuple_element_t<I, Tuple>::name.view())...};
        }(std::make_index_sequence<count<Tuple>>{});
    }
    // Empty when every scalar is U32, so an all-uint32_t kernel keeps today's header and compile hash.
    template <typename Tuple>
    static Group<ArgType> types_of() {
        return []<std::size_t... I>(std::index_sequence<I...>) {
            constexpr bool all_u32 =
                ((arg_type_of<typename std::tuple_element_t<I, Tuple>::type>() == ArgType::U32) && ...);
            if constexpr (all_u32) {
                return Group<ArgType>{};
            } else {
                return Group<ArgType>{arg_type_of<typename std::tuple_element_t<I, Tuple>::type>()...};
            }
        }(std::make_index_sequence<count<Tuple>>{});
    }

public:
    static constexpr std::size_t num_rtas = count<rta_entries>;
    static constexpr std::size_t num_crtas = count<crta_entries>;

    // ---- Schema (for the KernelSpec) ----
    static Group<std::string> rta_names() { return names_of<rta_entries>(); }
    static Group<ArgType> rta_types() { return types_of<rta_entries>(); }
    static Group<std::string> crta_names() { return names_of<crta_entries>(); }
    static Group<ArgType> crta_types() { return types_of<crta_entries>(); }
    static KernelSpec::RuntimeArgSchema schema() {
        return KernelSpec::RuntimeArgSchema{
            .runtime_arg_names = rta_names(),
            .common_runtime_arg_names = crta_names(),
            .runtime_arg_types = rta_types(),
            .common_runtime_arg_types = crta_types(),
        };
    }

    // The layout, built once. It covers the per-node section if there are Rta entries or no entries at
    // all, and the common section if there are Crta entries.
    static const std::shared_ptr<const ArgLayout>& layout() {
        static const std::shared_ptr<const ArgLayout> layout = [] {
            const KernelSpec::RuntimeArgSchema s = schema();
            if constexpr (num_crtas == 0) {
                return std::make_shared<const ArgLayout>(ArgLayout::per_node_only(s));
            } else if constexpr (num_rtas == 0) {
                return std::make_shared<const ArgLayout>(ArgLayout::common_only(s));
            } else {
                return std::make_shared<const ArgLayout>(ArgLayout::from_schema(s));
            }
        }();
        return layout;
    }

    // ---- Compile-time IDs ----
    template <ArgName Name>
    static consteval auto rta() {
        constexpr std::size_t i = detail::section_index_of<rta_entries, Name>();
        static_assert(i < num_rtas, "No runtime arg with this name in the ArgSchema");
        return RtaId<typename std::tuple_element_t<i, rta_entries>::type>{rta_offsets[i]};
    }
    template <ArgName Name>
    static consteval auto crta() {
        constexpr std::size_t i = detail::section_index_of<crta_entries, Name>();
        static_assert(i < num_crtas, "No common runtime arg with this name in the ArgSchema");
        return CrtaId<typename std::tuple_element_t<i, crta_entries>::type>{crta_offsets[i]};
    }

    // ---- Positional builder (extension) ----
    // Sets every per-node arg of one node, in schema order; the count is checked at compile time and
    // each value is converted to its arg's type.
    template <typename... Values>
        requires(sizeof...(Values) == num_rtas)
    static void set_node(KernelArgs& args, NodeIndex node, const Values&... values) {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (args.set(
                 node,
                 RtaId<typename std::tuple_element_t<I, rta_entries>::type>{rta_offsets[I]},
                 static_cast<typename std::tuple_element_t<I, rta_entries>::type>(values)),
             ...);
        }(std::index_sequence_for<Values...>{});
    }
    template <typename... Values>
        requires(sizeof...(Values) == num_rtas)
    static void set_node(KernelArgs& args, const NodeCoord& node, const Values&... values) {
        set_node(args, args.index_of(node), values...);
    }
};

}  // namespace tt::tt_metal
