// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>

namespace tt::tt_metal {

// ============================================================================
//  ArgType (PROTOTYPE: typed kernel arguments)
// ============================================================================
//
// The type of a named runtime or common runtime scalar argument. Each type takes a whole number of
// 32-bit words in the kernel's argument buffer: 4-byte types take one, 8-byte types take two
// (low word first). The kernel reads the arg as that type: get_arg(args::x) returns a T.
//
// An empty type list in a RuntimeArgSchema means every scalar is U32, which is today's layout.
enum class ArgType : uint8_t {
    U32,
    I32,
    F32,
    U64,
    I64,
};

// Words the type takes in an argument buffer.
constexpr uint32_t arg_type_words(ArgType type) { return (type == ArgType::U64 || type == ArgType::I64) ? 2u : 1u; }

// The C++ type name the kernel reads the arg as (used by kernel codegen).
constexpr std::string_view arg_type_cpp_name(ArgType type) {
    switch (type) {
        case ArgType::U32: return "uint32_t";
        case ArgType::I32: return "int32_t";
        case ArgType::F32: return "float";
        case ArgType::U64: return "uint64_t";
        case ArgType::I64: return "int64_t";
    }
    return "uint32_t";
}

constexpr std::string_view arg_type_name(ArgType type) {
    switch (type) {
        case ArgType::U32: return "U32";
        case ArgType::I32: return "I32";
        case ArgType::F32: return "F32";
        case ArgType::U64: return "U64";
        case ArgType::I64: return "I64";
    }
    return "?";
}

// The ArgType for a C++ type, for the types arguments may have.
template <typename T>
inline constexpr bool is_arg_type_v =
    std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t> || std::is_same_v<T, float> ||
    std::is_same_v<T, uint64_t> || std::is_same_v<T, int64_t>;

template <typename T>
    requires is_arg_type_v<T>
constexpr ArgType arg_type_of() {
    if constexpr (std::is_same_v<T, uint32_t>) {
        return ArgType::U32;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return ArgType::I32;
    } else if constexpr (std::is_same_v<T, float>) {
        return ArgType::F32;
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        return ArgType::U64;
    } else {
        return ArgType::I64;
    }
}

}  // namespace tt::tt_metal
