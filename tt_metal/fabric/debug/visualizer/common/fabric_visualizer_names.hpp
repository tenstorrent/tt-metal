// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// How the visualizer's files spell an enum value and a variant alternative's kind. The manifest and the decoded file
// both write them this way, so changing one changes both formats. Header-only.

#include <algorithm>
#include <cctype>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <variant>

#include <enchantum/enchantum.hpp>

namespace tt::tt_fabric::visualizer {

// The visualizer's spelling of an enumerator in lower case, e.g. FABRIC_2D is "fabric_2d".
inline std::string lower_name(std::string_view enumerator) {
    std::string name(enumerator);
    std::ranges::transform(name, name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name;
}

// The visualizer's spelling of an enum value: its enumerator's lower_name, e.g. FabricConfig::FABRIC_2D is
// "fabric_2d". A value with no enumerator name, such as a bitmask combination, is written as its number.
template <typename E>
std::string lower_enum_name(E value) {
    const auto enumerator = enchantum::to_string(value);
    if (enumerator.empty()) {
        return std::to_string(static_cast<std::underlying_type_t<E>>(value));
    }
    return lower_name(enumerator);
}

// The enum value `name` spells as lower_enum_name writes it, or nullopt when it spells none: an enumerator's
// lower_name, or the number of a value with no enumerator name.
template <typename E>
std::optional<E> parse_lower_enum_name(std::string_view name) {
    for (const auto value : enchantum::values<E>) {
        if (lower_enum_name(value) == name) {
            return value;
        }
    }
    std::underlying_type_t<E> number{};
    const auto [end, error] = std::from_chars(name.data(), name.data() + name.size(), number);
    if (name.empty() || error != std::errc{} || end != name.data() + name.size() ||
        !enchantum::to_string(static_cast<E>(number)).empty()) {
        return std::nullopt;
    }
    return static_cast<E>(number);
}

// The visualizer's spelling of a variant alternative's kind: its type's name in snake case, e.g. SiblingRouter is
// "sibling_router".
template <typename K>
std::string kind_name() {
    std::string name;
    for (const char c : enchantum::type_name<K>) {
        if (std::isupper(static_cast<unsigned char>(c)) && !name.empty()) {
            name += '_';
        }
        name += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return name;
}

template <typename... Kinds>
std::string kind_name(const std::variant<Kinds...>& kind) {
    return std::visit([]<typename K>(const K&) { return kind_name<K>(); }, kind);
}

}  // namespace tt::tt_fabric::visualizer
