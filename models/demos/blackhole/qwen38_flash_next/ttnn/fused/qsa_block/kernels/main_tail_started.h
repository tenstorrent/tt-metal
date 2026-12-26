// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The QSA tails' started handshake on the shared helper (fused/kernels/started.h): receivers raise on each core that
// writes into their buffers once they run this program; the writer waits for its raisers before its first write.  The
// (started count, call count) pair comes per program variant (named compile-time args started_count / started_calls;
// host: fused/started.py, keyed by tail and core set).  Data-movement kernels only.

#pragma once

#include "../../kernels/started.h"

FORCE_INLINE fused_started::Started tail_started() {
    return fused_started::Started{
        get_named_compile_time_arg_val("started_count"), get_named_compile_time_arg_val("started_calls")};
}

FORCE_INLINE void started_raise(uint32_t x, uint32_t y) { tail_started().raise(x, y); }

FORCE_INLINE void started_wait(uint32_t raisers) { tail_started().begin_and_wait(raisers); }
