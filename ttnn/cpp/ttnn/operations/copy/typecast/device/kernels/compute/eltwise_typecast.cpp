// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_hw_startup.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#ifdef OUT_SELF_LOOP
#include "api/compute/tile_move_copy.h"  // dummy_unpack
#endif

namespace ckl = compute_kernel_lib;

// The typecast ops pass per_core_block_cnt as a runtime arg, so their binary
// does not depend on how many blocks a core converts. get_arg also takes it as
// a compile-time arg, as some tests pass it.
void kernel_main() {
    const uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    constexpr uint32_t per_core_block_dim = get_arg(args::per_core_block_dim);
    // Passed explicitly rather than read off the buffers since an Int8 tensor is carried in a UInt8
    // buffer.
    constexpr uint32_t in_data_format = get_arg(args::in_data_format);
    constexpr uint32_t out_data_format = get_arg(args::out_data_format);
    DataflowBuffer dfb_in_obj(dfb::in);
    DataflowBuffer dfb_out_obj(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);

    // The raw kernel owned one output window per outer block: reserve and publish
    // per_core_block_dim output pages around its per-tile typecast walk. PerOuter expresses
    // that directly; the input retains its raw per-tile wait/pop lifecycle.
    constexpr auto input =
        ckl::input(dfb::in, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::DataFormatReconfig::Disabled);
    constexpr auto output = ckl::output(
        dfb::out, ckl::ReservePolicy::PerOuter, ckl::PushPolicy::PerOuter, ckl::DataFormatReconfig::Disabled);
    ckl::unary<ckl::Typecast<in_data_format, out_data_format>, input, output>(
        ckl::IterationShape::grid(per_core_block_cnt, per_core_block_dim), dfb_in_obj, dfb_out_obj);
#ifdef OUT_SELF_LOOP
    // Sharded output: there is no writer, so this kernel is the output shard's only producer and consumer
    // (self-loop). Pop everything it pushed so the buffer is left balanced; the tiles stay in place.
    // dummy_unpack orders the pop after the wait on Quasar (nothing unpacks this buffer).
    dfb_out_obj.wait_front(per_core_block_cnt * per_core_block_dim);
    dummy_unpack(dfb::out);
    dfb_out_obj.pop_front(per_core_block_cnt * per_core_block_dim);
#endif
}
