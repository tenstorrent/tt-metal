// SPDX-License-Identifier: Apache-2.0
// STREAMER role kernel: one streamer stage (streamer.hpp) per core, running the role's job table.
// Named compile-time args: w_cb, block_tiles, max_inflight, vc, rt, transpose_w, trace_addr.
// Per-core runtime args: NCRISC the weight segments; BRISC the job table then the destinations per job; TRISC the
// job table (per core: cores may own different numbers of output tiles).
#include "fused_common.hpp"
#include "streamer.hpp"

void kernel_main() {
    constexpr uint32_t w_cb = get_named_compile_time_arg_val("w_cb");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t rt = get_named_compile_time_arg_val("rt");
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    ncf::streamer::reader<
        w_cb,
        block_tiles,
        get_named_compile_time_arg_val("max_inflight"),
        get_named_compile_time_arg_val("vc")>(ncf::ArgCursor{0, false}, tr);
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t njobs = get_arg_val<uint32_t>(0);
    ncf::streamer::writer<rt>(ncf::ArgCursor{0, false}, ncf::ArgCursor{1 + ncf::streamer::JOB_WORDS * njobs, false}, tr);
#else
    ncf::streamer::compute<w_cb, block_tiles, rt, get_named_compile_time_arg_val("transpose_w") == 1>(
        ncf::ArgCursor{0, false}, tr);
#endif
}
