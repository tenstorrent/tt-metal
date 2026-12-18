// SPDX-License-Identifier: Apache-2.0
// STREAMER role kernel: one streamer stage (streamer.hpp) per core, running the role's job table.
// Named compile-time args: w_cb, block_tiles, max_inflight, vc, rt, transpose_w, trace_addr.
// Common runtime args (all RISCs): the job table. Per-core runtime args: NCRISC the weight segments, BRISC the
// destinations per job.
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
    ncf::streamer::writer<rt>(ncf::ArgCursor{0, true}, ncf::ArgCursor{0, false}, tr);
#else
    ncf::streamer::compute<w_cb, block_tiles, rt, get_named_compile_time_arg_val("transpose_w") == 1>(
        ncf::ArgCursor{0, true}, tr);
#endif
}
