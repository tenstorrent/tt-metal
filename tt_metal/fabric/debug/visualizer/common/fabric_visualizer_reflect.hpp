// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the visualizer's walks over a type ask of it, such as the manifest's serializer, which writes the visualizer's
// own types.

#include <array>
#include <cstddef>
#include <type_traits>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/concepts.hpp>

namespace tt::tt_fabric::visualizer {

// Whether T is a std::array. ttsl::is_specialization_v can't match it, since N isn't a type.
//
// If T is shaped like std::array<U, N>, then the second specialization is selected, and is_std_array_v<T> is true.
// Else, the first specialization is selected, and is_std_array_v<T> is false. N is a parameter too, so an array of any
// length matches.
// For example: is_std_array_v<std::array<int, 3>> = true, but is_std_array_v<int[3]> = false
template <typename T>
inline constexpr bool is_std_array_v = false;
template <typename T, std::size_t N>
inline constexpr bool is_std_array_v<std::array<T, N>> = true;

// A C array or a std::array.
template <typename T>
concept is_array = std::is_array_v<T> || is_std_array_v<T>;

// The type of T's member at Index.
template <std::size_t Index, typename T>
using member_type_t = std::remove_cvref_t<decltype(reflect::get<Index>(std::declval<T&>()))>;

// A struct whose members reflection can read: an aggregate that isn't an array or a union.
template <typename T>
concept is_reflectable_struct = !is_array<T> && !std::is_union_v<T> && ttsl::concepts::Reflectable<T>;

// Whether the struct walk writes a member of type Member: every member, unless the caller passes a trait of its own.
template <typename Member>
struct IsEveryMember : std::true_type {};

// A struct as an object of its members by name, in declaration order, each written by make_member_json(member). A
// member whose type IsMemberWritten is false for is left out.
template <
    template <typename> typename IsMemberWritten = IsEveryMember,
    is_reflectable_struct T,
    typename MakeMemberJson>
nlohmann::ordered_json make_struct_members_json(const T& value, MakeMemberJson&& make_member_json) {
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    reflect::for_each(
        [&](auto index) {
            if constexpr (IsMemberWritten<member_type_t<index, T>>::value) {
                out[std::string(reflect::member_name<index>(value))] = make_member_json(reflect::get<index>(value));
            }
        },
        value);
    return out;
}

// A range's elements as a list, in order, each written by make_element_json(element).
template <typename Range, typename MakeElementJson>
nlohmann::ordered_json make_range_elements_json(const Range& elements, MakeElementJson&& make_element_json) {
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto& element : elements) {
        out.push_back(make_element_json(element));
    }
    return out;
}

}  // namespace tt::tt_fabric::visualizer
