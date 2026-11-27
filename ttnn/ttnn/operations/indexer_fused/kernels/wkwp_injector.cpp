// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// [wk | weights_proj] injector: every kb_a x 4 K-block of wk, then every kb_a x Hw K-block of weights_proj, read
// once and multicast to the A cells. Its own cb_wk_block / cb_wp_block are the staging slots (same addresses as the
// receivers'), so source and destination addresses coincide.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

template <typename Accessor, typename Pipe>
FORCE_INLINE void stream_weight(
    uint32_t cb,
    const Accessor& src,
    Pipe& pipe,
    uint32_t kb_a,
    uint32_t num_k_blocks,
    uint32_t cols,
    uint32_t tile_bytes) {
    const uint32_t block_tiles = kb_a * cols;
    for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
        cb_reserve_back(cb, block_tiles);
        const uint32_t dst = get_write_ptr(cb);
        for (uint32_t t = 0; t < block_tiles; ++t) {
            noc_async_read_tile(kb * block_tiles + t, src, dst + t * tile_bytes);
        }
        noc_async_read_barrier();
        pipe.send(dst, dst, block_tiles * tile_bytes);
        cb_push_back(cb, block_tiles);
        cb_wait_front(cb, block_tiles);
        cb_pop_front(cb, block_tiles);
    }
}

void kernel_main() {
    constexpr uint32_t cb_wk_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wp_block = get_compile_time_arg_val(1);
    constexpr uint32_t kb_a = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(3);
    constexpr uint32_t Hw = get_compile_time_arg_val(4);
    constexpr uint32_t wk_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t wp_tile_bytes = get_compile_time_arg_val(6);
    constexpr auto wk_args = TensorAccessorArgs<7>();
    constexpr auto wp_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;

    const auto wk = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(0), wk_tile_bytes);
    const auto wp = TensorAccessor(wp_args, get_common_arg_val<uint32_t>(1), wp_tile_bytes);

    Noc noc;
    auto pipe = mc.sender(noc);
    // K-block kb of a (Kt_a x cols) row-major weight is pages kb*kb_a*cols .. +kb_a*cols: contiguous.
    stream_weight(cb_wk_block, wk, pipe, kb_a, num_k_blocks, 4, wk_tile_bytes);
    stream_weight(cb_wp_block, wp, pipe, kb_a, num_k_blocks, Hw, wp_tile_bytes);
}
