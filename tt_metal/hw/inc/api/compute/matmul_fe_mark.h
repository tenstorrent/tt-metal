// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#ifdef ARCH_BLACKHOLE

// Compile-time marks a kernel's source sets as it is parsed: completing set<N> makes used(tag<N>) callable, so
// is_used<N>(0) reads true from that point on. tag 3: the kernel names a fast tilize init.
namespace ckernel::matmul_fe_mark {
// Tags 1 and 2 are the self-test's below; 3 is set by the fast tilize inits (tilize.h)
inline constexpr int tag_self_test_direct = 1;
inline constexpr int tag_self_test_dependent = 2;
inline constexpr int tag_fast_tilize = 3;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
template <int>
struct tag {
    friend auto used(tag);
};
#pragma GCC diagnostic pop
// A probe that ran before a later mark keeps its earlier result, so a false only means not marked yet (source order is not
// execution order). GCC 15 accepts that; GCC 16 reports it as -Wsfinae-incomplete, which is silenced here.
#pragma GCC diagnostic push
#if __GNUC__ >= 16
#pragma GCC diagnostic ignored "-Wsfinae-incomplete"
#endif
template <int N>
struct set {
    friend auto used(tag<N>) { return true; }
};
#pragma GCC diagnostic pop
template <int N = 0, typename = decltype(used(tag<N>{}))>
constexpr bool is_used(int) {
    return true;
}
template <int N = 0>
constexpr bool is_used(...) {
    return false;
}
// every kernel build checks the pattern on spare tags, so a compiler that stops honouring it fails here, not silently
inline constexpr auto self_test_set = sizeof(set<tag_self_test_direct>);
static_assert(is_used<tag_self_test_direct>(0), "matmul_fe_mark: a completed set<N> must make used(tag<N>) callable");
static_assert(!is_used<tag_self_test_dependent>(0), "matmul_fe_mark: an untouched tag<N> must read unused");
// The route the fast tilize inits set tag 3 by: a default template argument that depends on the caller's template argument,
// completed during overload resolution of the call
template <bool dependent, std::size_t = sizeof(set<tag_self_test_dependent + 0 * dependent>)>
constexpr bool self_test_dependent_mark() {
    return true;
}
static_assert(self_test_dependent_mark<true>(), "matmul_fe_mark: the dependent default-argument call must resolve");
static_assert(is_used<tag_self_test_dependent>(0), "matmul_fe_mark: a dependent default argument must complete set<N>");
}  // namespace ckernel::matmul_fe_mark
#endif
