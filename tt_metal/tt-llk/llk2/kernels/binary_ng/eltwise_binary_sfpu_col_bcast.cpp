// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng/compute/eltwise_binary_sfpu_col_bcast.cpp
// (SFPU add / sub / mul where one operand is one tile column: the LLK column broadcast), for the forms
// BinaryNgDeviceOperation's factory selects (binary_ng.h; BCAST_FLUSH_ZEROS = 0, so 1.0's exact_col_bcast and
// keep_zero_sign are on). SRC_BCAST_B = 1: b (c_1) is the column, SRC_BCAST = 1: a (c_0).
// Runtime args: num_tiles, tile_freq, tile_start (1.0's). Per group of tile_freq output tiles (the first starts at
// tile_start, the last may be shorter): wait the column tile; per tile wait the other operand, copy<{.bcast = Col,
// .exact_col}> the column tile into its Dest tile (1.0 unary_bcast<COL>, MOVB2D), copy the other into its Dest tile
// (a in tile 0, b in tile 1, as 1.0's offsets), a OP b on the SFPU, pack tile 0 into c_2, pop the other; then pop the
// column tile.

#include <cstdint>

#include "tt_metal/tt-llk/llk2/kernels/binary_ng/binary_ng.h"

#if SRC_BCAST == SRC_BCAST_B
#error "binary_ng 2.0 eltwise_binary_sfpu_col_bcast: exactly one of SRC_BCAST and SRC_BCAST_B"
#endif
#if BCAST_FLUSH_ZEROS
#error "binary_ng 2.0 eltwise_binary_sfpu_col_bcast: BCAST_FLUSH_ZEROS is not ported (the factory keeps 1.0)"
#endif

namespace
{

using namespace llk2_binary_ng;

constexpr llk::copy_modifiers col_bcast = llk::copy_modifiers {false, llk::Broadcast::Col, true, true};
#if SRC_BCAST_B
constexpr const llk::Spec& col_spec   = b_spec;
constexpr const llk::Spec& other_spec = a_spec;
constexpr std::uint32_t col_tile      = 1;
constexpr std::uint32_t other_tile    = 0;
constexpr tt::CBIndex col_cb          = tt::CBIndex::c_1;
constexpr tt::CBIndex other_cb        = tt::CBIndex::c_0;
#else
constexpr const llk::Spec& col_spec   = a_spec;
constexpr const llk::Spec& other_spec = b_spec;
constexpr std::uint32_t col_tile      = 0;
constexpr std::uint32_t other_tile    = 1;
constexpr tt::CBIndex col_cb          = tt::CBIndex::c_0;
constexpr tt::CBIndex other_cb        = tt::CBIndex::c_1;
#endif
static_assert(
    llk::copy_dest_format(col_spec, col_bcast, llk::kernel_settings) == sfpu_dest_format, "binary_ng 2.0: the column lands in the Dest format of the other");

template <class Col, class Other, class Out>
inline __attribute__((always_inline)) void process_group(Col& cb_col, Other& cb_other, Out& cb_out, const std::uint32_t freq, const std::uint32_t start)
{
    auto xc = llk::wait_front<col_spec>(cb_col);
    for (std::uint32_t j = start; j < freq; ++j)
    {
        auto xo  = llk::wait_front<other_spec>(cb_other);
        auto acc = llk::reserve_back<PairRing>();
        llk::copy<col_bcast>(xc, llk::tile(acc, col_tile));
        llk::copy(xo, llk::tile(acc, other_tile));
        auto o = llk::reserve_back<c_spec>(cb_out);
        if constexpr (op == op_add)
        {
            llk::pack(llk::vec_add<nearest_even>(llk::tile(acc, 0), llk::tile(acc, 1)), o);
        }
        else if constexpr (op == op_sub)
        {
            llk::pack(llk::vec_sub<nearest_even>(llk::tile(acc, 0), llk::tile(acc, 1)), o);
        }
        else
        {
            llk::pack(llk::vec_mul(llk::tile(acc, 0), llk::tile(acc, 1)), o);
        }
        llk::release(acc);
        llk::release(o);
        llk::release(xo);
    }
    llk::release(xc);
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

    CircularBuffer cb_col(col_cb);
    CircularBuffer cb_other(other_cb);
    CircularBuffer cb_out(tt::CBIndex::c_2);

    const std::uint32_t complete_iterations  = (num_tiles + tile_start) / tile_freq;
    const std::uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;

    for (std::uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0)
    {
        process_group(cb_col, cb_other, cb_out, tile_freq, tile_start);
    }
    if (remaining_iterations > 0)
    {
        process_group(cb_col, cb_other, cb_out, remaining_iterations, tile_start);
    }
}
