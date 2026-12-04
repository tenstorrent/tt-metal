// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_sharded_to_interleaved — output_dtype conversion (Refinement 4; TILE only, used only when the
// requested output dtype differs from the input's).
//
// One block operation: repack the whole resident shard (cb_input_shard, zero-copy, every slot
// pushed by the writer at launch) tile by tile into cb_converted in the output format. The format
// change is the unpack -> DEST -> pack round trip itself; the copy helper owns init, the DEST
// window, the CB handshakes and the data-format reconfig. cb_converted holds the whole shard, so the
// pack never waits on the writer.
//
// CT args: cb_input_shard, cb_converted, shard_slots

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_input_shard = get_compile_time_arg_val(0);
    constexpr uint32_t cb_converted = get_compile_time_arg_val(1);
    constexpr uint32_t shard_slots = get_compile_time_arg_val(2);

    compute_kernel_hw_startup(cb_input_shard, cb_converted);

    DataflowBuffer in(cb_input_shard);
    DataflowBuffer out(cb_converted);
    ckl::copy<ckl::input(cb_input_shard), ckl::output(cb_converted)>(ckl::IterationShape::tiles(shard_slots), in, out);
}
