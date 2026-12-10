// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A kernel-library multicast channel whose arguments arrive as named array arguments: the channel's compile-time
// words in the compile-time array `<prefix>_mcast_ct` and its per-core runtime words in the runtime array
// `<prefix>_mcast_rt` (an absent channel's `<prefix>_mcast_rt` is a one-word compile-time array, never read). Its
// semaphores are the bindings `<prefix>_mcast_<role>`, named by the `<prefix>_mcast_<role>_type` defines. The host
// side is `rms_norm_mcast.attach_mcast` / `attach_absent_mcast`.
//
//   constexpr auto channel = MCAST_ARRAY_ARGS(prefix);
//   auto sender = channel.sender(noc);
//
// The channel object is the kernel library's McastArgsImpl, so senders, receivers and pipes are the library's.

#include <cstdint>

#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/mcast_common_metal2.hpp"

namespace rms_norm_mcast {

// The channel's compile-time words: a compile-time array argument.
template <auto WORDS>
struct ArrayCompileTime {
    constexpr uint32_t operator[](uint32_t index) const { return WORDS.value[index]; }
};

// The channel's runtime words: an array argument read in place (a view keeps only an offset into it).
template <auto WORDS>
struct ArrayRuntime {
    uint32_t offset;
    static uint32_t read(uint32_t index) { return get_arg(WORDS)[index]; }
    static ArrayRuntime coordinates(uint32_t index) { return {index}; }
    uint32_t operator[](uint32_t index) const { return read(offset + index); }
};

}  // namespace rms_norm_mcast

// The runtime view of channel `prefix`, for code that builds the library's pipes itself.
#define MCAST_ARRAY_RUNTIME(prefix) rms_norm_mcast::ArrayRuntime<args::TT_MCAST_METAL2_NAME(prefix, rt)>

#define MCAST_ARRAY_ARGS(prefix)                                                                               \
    dataflow_kernel_lib::detail::McastArgsImpl<                                                                \
        (get_arg(args::TT_MCAST_METAL2_NAME(prefix, ct))[0] != dataflow_kernel_lib::mcast_wire::ABSENT),       \
        dataflow_kernel_lib::detail::                                                                          \
            mcast_metadata<rms_norm_mcast::ArrayCompileTime<args::TT_MCAST_METAL2_NAME(prefix, ct)>, false>(), \
        MCAST_ARRAY_RUNTIME(prefix),                                                                           \
        TT_MCAST_METAL2_NAME(prefix, data_ready_type),                                                         \
        TT_MCAST_METAL2_NAME(prefix, consumer_ready_type),                                                     \
        TT_MCAST_METAL2_NAME(prefix, signal_source_type)> {}
