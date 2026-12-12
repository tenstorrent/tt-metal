// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu.cpp (SFPU
// add / sub / mul where one operand is one tile reused for tile_freq output tiles: the reader-filled scalar or
// column broadcast), for the forms BinaryNgDeviceOperation's factory selects (binary_ng.h). BCAST_INPUT 0: a (c_0) is
// the reused operand, 1: b (c_1).
// Runtime args: num_tiles, tile_freq, tile_start (1.0's). Per group of tile_freq output tiles (the first starts at
// tile_start, the last may be shorter): wait the reused tile; per tile wait the other operand, copy a to Dest tile 0
// and b to Dest tile 1, a OP b on the SFPU, pack tile 0 into c_2, pop the other; then pop the reused tile.

#include <cstdint>

#include "tt_metal/tt-llk/llk2/kernels/binary_ng/binary_ng.h"

#if !defined(BCAST_INPUT)
#error "binary_ng 2.0 eltwise_binary_sfpu: BCAST_INPUT (0 or 1) comes from the factory"
#endif

namespace
{

template <class Bcast, class Other, class Out>
inline __attribute__((always_inline)) void process_group(Bcast& cb_bcast, Other& cb_other, Out& cb_out, const std::uint32_t freq, const std::uint32_t start)
{
    using namespace llk2_binary_ng;
#if BCAST_INPUT
    auto xb = llk::wait_front<b_spec>(cb_bcast);
    for (std::uint32_t j = start; j < freq; ++j)
    {
        auto xa = llk::wait_front<a_spec>(cb_other);
        sfpu_tile(xa, xb, cb_out);
        llk::release(xa);
    }
    llk::release(xb);
#else
    auto xa = llk::wait_front<a_spec>(cb_bcast);
    for (std::uint32_t j = start; j < freq; ++j)
    {
        auto xb = llk::wait_front<b_spec>(cb_other);
        sfpu_tile(xa, xb, cb_out);
        llk::release(xb);
    }
    llk::release(xa);
#endif
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);
    const std::uint32_t tile_freq = get_arg_val<std::uint32_t>(1);
    std::uint32_t tile_start      = get_arg_val<std::uint32_t>(2);

    if (num_tiles == 0)
    {
        return;
    }

    CircularBuffer cb_a(tt::CBIndex::c_0);
    CircularBuffer cb_b(tt::CBIndex::c_1);
    CircularBuffer cb_out(tt::CBIndex::c_2);
#if BCAST_INPUT
    CircularBuffer& cb_bcast = cb_b;
    CircularBuffer& cb_other = cb_a;
#else
    CircularBuffer& cb_bcast = cb_a;
    CircularBuffer& cb_other = cb_b;
#endif

    const std::uint32_t complete_iterations  = (num_tiles + tile_start) / tile_freq;
    const std::uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (std::uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0)
    {
        process_group(cb_bcast, cb_other, cb_out, tile_freq, tile_start);
    }
    if (remaining_iterations > 0)
    {
        process_group(cb_bcast, cb_other, cb_out, remaining_iterations, tile_start);
    }
}
