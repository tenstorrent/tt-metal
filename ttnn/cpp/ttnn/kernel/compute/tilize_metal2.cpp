// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// KEEP IN SYNC WITH: tilize.cpp (this directory)
//
// This is the Metal 2.0 fork of that kernel. Same logic, expressed against the Metal 2.0
// named-binding APIs: the hardcoded tt::CBIndex::c_0 / c_16 buffer indices became the `dfb::in` /
// `dfb::out` DFB bindings, and the two positional CTAs became named arguments. `dfb::` handles flow
// straight into the kernel-lib's uint32_t template parameters and into compute_kernel_hw_startup via
// DFBBindingToken's constexpr conversion. A behavioural change to either one must be mirrored in the
// other.
//
// The fork exists because the legacy original in this shared kernel pool is also bound by the three
// data_movement/tilize factories, which are still on the legacy host API; it lives alongside the
// original rather than replacing it. Once that op is ported, delete the original and rename this file
// over it.
//
// TODO(#52228): retire this duplication. The issue records why it exists, the full consumer
// list, and the sunset plan: https://github.com/tenstorrent/tt-metal/issues/52228
//
// Binding vocabulary a Metal 2.0 KernelSpec must supply for this source:
//   dfb::in  — row-major input DFB, bound CONSUMER
//   dfb::out — tiled output DFB, bound PRODUCER
//   args::per_core_block_cnt — runtime arg, so one binary serves every height
//   args::per_core_block_tile_cnt — compile-time arg

#include <cstdint>

#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef OUT_SELF_LOOP
#include "api/compute/tile_move_copy.h"  // dummy_unpack
#endif

void kernel_main() {
    const uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    // A program over the whole grid leaves the cores past the work idle; the
    // helper asserts at least one block.
    if (per_core_block_cnt == 0) {
        return;
    }
    constexpr uint32_t per_core_block_tile_cnt = get_arg(args::per_core_block_tile_cnt);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    // Declared separately: the two buffers may deduce different access-pattern types (a BLOCKED producer on
    // the input, STRIDED on the output), and one declaration must deduce a single type.
    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);

    // Use lossless tilize for fp32 inputs to preserve exact values (fast tilize truncates fp32 → tf32)
    constexpr auto fp32_mode = compute_kernel_lib::is_fp32_input_format<dfb::in>()
                                   ? compute_kernel_lib::tilize_config::Fp32Mode::Lossless
                                   : compute_kernel_lib::tilize_config::Fp32Mode::Fast;

    compute_kernel_lib::tilize<
        per_core_block_tile_cnt,
        dfb::in,
        dfb::out,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure,
        fp32_mode>(in, out, per_core_block_cnt);
#ifdef OUT_SELF_LOOP
    // Sharded output (embeddings): there is no writer, so this kernel is the output shard's only producer and
    // consumer (self-loop). Pop everything it pushed so the buffer is left balanced; the tiles stay in place.
    // dummy_unpack orders the pop after the wait on Quasar (nothing unpacks this buffer).
    out.wait_front(per_core_block_cnt * per_core_block_tile_cnt);
    dummy_unpack(dfb::out);
    out.pop_front(per_core_block_cnt * per_core_block_tile_cnt);
#endif
}
