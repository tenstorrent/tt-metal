// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#ifdef ARCH_BLACKHOLE

// Compile-time marks a kernel's source sets as it is parsed: completing set<N> makes used(tag<N>) callable, so
// is_used<N>(0) reads true from that point on. tag 3: the kernel names a fast tilize init.
namespace ckernel::matmul_fe_mark {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
template <int>
struct tag {
    friend auto used(tag);
};
#pragma GCC diagnostic pop
// A probe that ran before a later mark keeps its earlier result, as on GCC 15; GCC 16 reports that as an error.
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
inline constexpr auto self_test_set = sizeof(set<1>);
static_assert(is_used<1>(0), "matmul_fe_mark: a completed set<N> must make used(tag<N>) callable");
static_assert(!is_used<2>(0), "matmul_fe_mark: an untouched tag<N> must read unused");
}  // namespace ckernel::matmul_fe_mark
#endif
