// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#ifndef TT_METAL_COMPILE_TIME_ARGS_H
#define TT_METAL_COMPILE_TIME_ARGS_H

#include <array>
#include <cstdint>
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
#include <string_view>
#endif

template <class T, class... Ts>
FORCE_INLINE constexpr std::array<T, sizeof...(Ts)> make_array(Ts... values) {
    return {T(values)...};
}

#ifndef KERNEL_COMPILE_TIME_ARGS
#define KERNEL_COMPILE_TIME_ARGS
#endif

constexpr auto kernel_compile_time_args = make_array<std::uint32_t>(KERNEL_COMPILE_TIME_ARGS);

template <uint32_t Idx>
constexpr uint32_t get_ct_arg() {
    static_assert(Idx < kernel_compile_time_args.size(), "Index out of range");
    return kernel_compile_time_args[Idx];
}

#ifdef KERNEL_COMPILE_TIME_ARG_MAP
namespace {
constexpr std::pair<std::string_view, uint32_t> named_args_map[] = {KERNEL_COMPILE_TIME_ARG_MAP};
}
#endif

// TODO #28026: Migrate to C++20 standards when available, see related issue for more details.
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
constexpr uint32_t get_named_ct_arg(std::string_view name) {
    for (const auto& [arg_name, arg_value] : named_args_map) {
        if (name == arg_name) {
            return arg_value;
        }
    }
    // This should never be reached if the named argument is defined in KERNEL_COMPILE_TIME_ARG_MAP.
    // Upon reaching this point, compilation should fail.
    // Note: Compilation currently fails with a segfault.
    __builtin_unreachable();  // Invalid named compile time argument
}

// True when `name` is exactly prefix + decimal(index) + suffix, with the index written without leading zeros.
constexpr bool is_indexed_ct_arg_name(
    std::string_view name, std::string_view prefix, uint32_t index, std::string_view suffix) {
    // Get the number of digits that index takes up in decimal.
    size_t num_digits = 1;
    for (uint32_t rest = index / 10; rest != 0; rest /= 10) {
        num_digits++;
    }

    // Check that the length of the name is exactly the
    // length of the prefix + the length of the index + the length of the suffix.
    if (name.size() != prefix.size() + num_digits + suffix.size()) {
        return false;
    }

    // Check that the prefix and suffix are present in the name.
    if (name.substr(0, prefix.size()) != prefix || name.substr(prefix.size() + num_digits) != suffix) {
        return false;
    }

    // Check that the index is present in the name.
    for (size_t pos = prefix.size() + num_digits; pos > prefix.size(); pos--) {
        if (name[pos - 1] != static_cast<char>('0' + index % 10)) {
            return false;
        }
        index /= 10;
    }
    return true;
}

// clang-format off
/**
 * Returns the value of the named compile time argument whose name is prefix, then index in decimal, then suffix: for
 * example "SENDER_CH_3_ACK_NOC_ID" for ("SENDER_CH_", 3, "_ACK_NOC_ID"). Lets a kernel read a family of named
 * arguments in a loop bounded by another compile time argument. A name that was not passed fails compilation, as with
 * `get_named_compile_time_arg_val`.
 * Note: Return value must be stored in a constexpr variable to guarantee compile time evaluation.
 *
 * Return value: constexpr uint32_t
 *
 * | Argument              | Description                              | Type             | Valid Range   | Required |
 * |-----------------------|------------------------------------------|------------------|---------------|----------|
 * | prefix                | Text before the index                    | string literal   | any           | True     |
 * | index                 | Index, written in decimal in the name    | uint32_t         | any           | True     |
 * | suffix                | Text after the index                     | string literal   | any           | True     |
 */
// clang-format on
constexpr uint32_t get_named_ct_arg_indexed(std::string_view prefix, uint32_t index, std::string_view suffix) {
    for (const auto& [arg_name, arg_value] : named_args_map) {
        if (is_indexed_ct_arg_name(arg_name, prefix, index, suffix)) {
            return arg_value;
        }
    }
    // As in get_named_ct_arg, reaching this during constant evaluation fails compilation.
    __builtin_unreachable();  // Invalid named compile time argument
}

// clang-format off
/**
 * Returns the named compile time arguments prefix + i + suffix for i in [0, N), each cast to T. See
 * get_named_ct_arg_indexed. Store the result in a static constexpr variable so it is evaluated at compile time and no
 * lookup data reaches the binary.
 *
 * Return value: constexpr std::array<T, N>
 *
 * | Argument              | Description                              | Type             | Valid Range   | Required |
 * |-----------------------|------------------------------------------|------------------|---------------|----------|
 * | T                     | Element type                             | template type    | integral      | True     |
 * | N                     | Number of indices to read                | template size_t  | any           | True     |
 * | prefix                | Text before the index                    | string literal   | any           | True     |
 * | suffix                | Text after the index                     | string literal   | any           | True     |
 */
// clang-format on
template <typename T, std::size_t N>
constexpr std::array<T, N> named_ct_arg_array(std::string_view prefix, std::string_view suffix) {
    std::array<T, N> values{};
    for (std::size_t i = 0; i < N; i++) {
        values[i] = static_cast<T>(get_named_ct_arg_indexed(prefix, i, suffix));
    }
    return values;
}

// clang-format off
/**
 * Returns, for i in [0, N), the named compile time argument prefix + (i + index_offset) + suffix cast to T where
 * present[i] is true, and absent_value where it is false. Only the present names are looked up, so the others need not
 * be passed. See named_ct_arg_array.
 *
 * Return value: constexpr std::array<T, N>
 *
 * | Argument              | Description                                  | Type                 | Valid Range | Required |
 * |-----------------------|----------------------------------------------|----------------------|-------------|----------|
 * | T                     | Element type                                 | template type        | integral    | True     |
 * | N                     | Number of indices                            | template size_t      | any         | True     |
 * | prefix                | Text before the index                        | string literal       | any         | True     |
 * | suffix                | Text after the index                         | string literal       | any         | True     |
 * | present               | Which indices to read                        | std::array<bool, N>  | any         | True     |
 * | absent_value          | The value at an index that is not read       | T                    | any         | True     |
 * | index_offset          | Added to i to form the name's index          | size_t               | any         | False    |
 */
// clang-format on
template <typename T, std::size_t N>
constexpr std::array<T, N> named_ct_arg_array_if(
    std::string_view prefix,
    std::string_view suffix,
    const std::array<bool, N>& present,
    T absent_value,
    std::size_t index_offset = 0) {
    std::array<T, N> values{};
    for (std::size_t i = 0; i < N; i++) {
        values[i] =
            present[i] ? static_cast<T>(get_named_ct_arg_indexed(prefix, i + index_offset, suffix)) : absent_value;
    }
    return values;
}
#endif

// clang-format off
/**
 * Returns the value of a constexpr argument from kernel_compile_time_args array provided during kernel creation using
 * CreateKernel calls.
 *
 * Return value: constexpr uint32_t
 *
 * | Argument              | Description                        | Type                  | Valid Range | Required |
 * |-----------------------|------------------------------------|-----------------------|-------------|----------|
 * | arg_idx               | The index of the argument          | uint32_t              | 0 to 31     | True     |
 */
// clang-format on
#define get_compile_time_arg_val(arg_idx) get_ct_arg<arg_idx>()

// clang-format off
/**
 * Returns the value of a named constexpr argument from kernel_compile_time_args array provided during kernel creation using
 * CreateKernel calls. The name-to-index mapping is defined via KERNEL_COMPILE_TIME_ARG_MAP. Migrating all existing kernels to
 * use named compile time arguments is not a trivial task, so backward-compatibility is maintained by allowing the use of the
 * get_compile_time_arg_val function with an index. get_compile_time_arg_val can be deprecated in the future upon completion
 * of the migration and by request. See vecadd_multi_core.cpp for an example of how to use named compile time arguments.
 * Note: Return value must be stored in a constexpr variable to guarantee compile time evaluation.
 *
 * Return value: constexpr uint32_t
 *
 * | Argument              | Description                        | Type                  | Valid Range | Required |
 * |-----------------------|------------------------------------|-----------------------|-------------|----------|
 * | arg_name              | The name of the argument           | string literal        | defined names | True   |
 */
// clang-format on
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
constexpr uint32_t get_named_compile_time_arg_val(std::string_view name) { return get_named_ct_arg(name); }
#endif

#endif  // TT_METAL_COMPILE_TIME_ARGS_H
