// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Companion to report_page_size.cpp, exercising the RuntimePageSize (dynamic page-size)
// relaxation on its home turf -- the device TensorAccessorArgs -- in isolation from Metal 2.0 tensor bindings.
//
// Metal 2.0 kernel, but its two accessors are built from positional args, not from tensor bindings: the
// compile-time varargs are the compile-time args of the host's TensorAccessorArgs for the input and the output, and
// the common runtime varargs are the common runtime args of the input's. The kernel has no named common runtime
// args and no tensor bindings, so common runtime vararg i is common runtime arg i.
//
// The INPUT TensorAccessorArgs has the RuntimePageSize bit set in its args_config CTA word
// and its aligned-page-size CTA slot OMITTED ("A-collapse"), so the page size is sourced
// from a common runtime arg instead of a compile-time arg.
//
// We build the input accessor with the explicit 3-arg ctor (args, addr, page_size), mirroring
// what the Metal 2.0 binding token does internally. With RUNTIME_CRTA_OFFSET defined, the input's common runtime
// args start at that offset, which is given to the args object at runtime, and the accessor is built with the
// 2-arg ctor, which must then read the page size from those args.
//
// Reports two words, at the L1 address given by the runtime arg "result_addr", for host verification:
//   result[0] = input accessor's aligned page size  -> must equal the common-runtime-arg value
//               (proves get_aligned_page_size() reads the CRTA, not a stale/zero static slot)
//   result[1] = output accessor's aligned page size  -> must equal its static CTA value
//               (proves the input's A-collapse left the *next* accessor's CTA offset intact)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "risc_common.h"
#endif

void kernel_main() {
    const uint32_t input_addr = get_arg(args::input_addr);
    const uint32_t output_addr = get_arg(args::output_addr);
    const uint32_t result_addr = get_arg(args::result_addr);

    constexpr uint32_t input_ta_cta_offset = 0;
#ifdef RUNTIME_CRTA_OFFSET
    // The input's common runtime args start at an offset given to the args object, not in its type.
    constexpr auto input_ta_args = TensorAccessorArgs<input_ta_cta_offset>(RUNTIME_CRTA_OFFSET);
#else
    // The default-constructed args reads common arg index 0.
    constexpr auto input_ta_args = TensorAccessorArgs<input_ta_cta_offset>();
#endif

    // A-collapse: the input accessor consumes one fewer CTA word (no page-size slot), so the
    // output accessor's CTA offset must come from next_compile_time_args_offset(), not a fixed +2.
    constexpr uint32_t output_ta_cta_offset = input_ta_args.next_compile_time_args_offset();
    constexpr auto output_ta_args = TensorAccessorArgs<output_ta_cta_offset>();

#ifdef RUNTIME_CRTA_OFFSET
    // 2-arg ctor: the accessor must take the page size from these args, at their offset.
    auto input_accessor = TensorAccessor(input_ta_args, input_addr);
#else
    // 3-arg ctor: feed the page size from the args getter (which reads the CRTA), mirroring the
    // Metal 2.0 binding token.
    auto input_accessor = TensorAccessor(input_ta_args, input_addr, input_ta_args.get_aligned_page_size());
#endif
    auto output_accessor = TensorAccessor(output_ta_args, output_addr);

    CoreLocalMem<uint32_t> result(result_addr);
    result[0] = input_accessor.get_aligned_page_size();
    result[1] = output_accessor.get_aligned_page_size();
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Quasar L1 is cacheable: flush so the host sees the values in node memory.
    flush_l2_cache_range(result_addr, 2 * sizeof(uint32_t));
#endif
}
