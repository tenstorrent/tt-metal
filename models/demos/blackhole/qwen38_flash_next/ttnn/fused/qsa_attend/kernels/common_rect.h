// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend data-movement helper (compute kernels do not include it).

#pragma once

#include "../../halfprog/kernels/halfprog.h"
#include "../../kernels/started.h"

namespace qsa_attend {

// halfprog::Rect from five common runtime args at `first` (every kernel here takes common runtime args only).
FORCE_INLINE halfprog::Rect common_rect(uint32_t first) {
    return halfprog::Rect{
        get_common_arg_val<uint32_t>(first),
        get_common_arg_val<uint32_t>(first + 1),
        get_common_arg_val<uint32_t>(first + 2),
        get_common_arg_val<uint32_t>(first + 3),
        get_common_arg_val<uint32_t>(first + 4)};
}

FORCE_INLINE fused_started::Started ready_started() {
    return fused_started::Started{
        get_named_compile_time_arg_val("ready_count"), get_named_compile_time_arg_val("ready_calls")};
}

FORCE_INLINE fused_started::Started lready_started() {
    return fused_started::Started{
        get_named_compile_time_arg_val("lready_count"), get_named_compile_time_arg_val("lready_calls")};
}

// Every data-movement kernel ends (on every path) with no NoC transaction in flight: reads, writes and the
// non-posted atomics (posts, raises) acked; a kernel completing with pending atomics races the next program (watcher
// "inter-kernel data race", d3).
FORCE_INLINE void noc_quiesce() {
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

}  // namespace qsa_attend
