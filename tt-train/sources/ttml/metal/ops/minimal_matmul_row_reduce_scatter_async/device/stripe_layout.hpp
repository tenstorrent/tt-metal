// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "kernels/minimal_matmul_row_reduce_scatter_async_utils.hpp"

namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async {
// Output tiles per fabric packet: as many as a landed increment rides behind (send_on_grid.cpp).
inline constexpr uint32_t kTilesPerPacket = 2;

// The product's rows (M) are split into one stripe per device, and every core owns the same piece of each stripe: a
// run of the stripe's rows (its m piece, shared by the cores of an in0 chain) by a run of the columns (its n piece,
// shared by the cores of an in1 chain). A core works through its piece in M blocks x N blocks, once per ring step.
struct StripeLayout {
    uint32_t ring_size = 1;
    uint32_t stripe_tiles = 0;  // rows of the product per device
    uint32_t m_cores = 1;       // in0 chains: the cores a stripe's rows are spread over
    uint32_t n_cores = 1;       // in1 chains: the cores the columns are spread over
    uint32_t N_tiles = 0;
    uint32_t m_piece_tiles = 0;  // widest m piece (narrower ones pad up to it)
    uint32_t M_blocks = 0;       // per core
    uint32_t n_piece_tiles = 0;  // widest n piece (narrower ones pad up to it)
    uint32_t N_blocks = 0;       // per core
    uint32_t num_dirs = 1;
    uint32_t n_first = 0;  // width of the first n piece, which can be narrower than the others

    mmrs::Span m_piece(uint32_t m_core) const;  // inside a stripe
    mmrs::Span n_piece(uint32_t n_core) const;
    mmrs::Span m_block(uint32_t mb) const;  // inside the widest m piece
    mmrs::Span n_block(uint32_t n_core, uint32_t nb) const;
    uint32_t blocks_per_step(uint32_t dir) const;
    bool stages_in_l1(uint32_t K_tiles, uint32_t producers_per_sender, uint32_t tiles_per_packet) const;
};

// narrow_first_n_piece: the first n piece gives up one column per N block to the others. Its cores are the in0
// injectors, which with transpose_a also transpose in0 for their whole chain.
StripeLayout make_stripe_layout(
    uint32_t M_tiles,
    uint32_t N_tiles,
    uint32_t ring_size,
    uint32_t m_cores,
    uint32_t n_cores,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t num_dirs,
    bool narrow_first_n_piece = false);

// Output tiles per core over a whole call once every stripe's rows are padded over m_cores and the columns over
// n_cores.
uint64_t padded_work_per_core(
    uint32_t M_tiles, uint32_t N_tiles, uint32_t ring_size, uint32_t m_cores, uint32_t n_cores);

// Whether a stripe's rows are spread along the grid's x axis (else along y): whichever leaves less padded work per
// core.
bool rows_on_grid_x(uint32_t M_tiles, uint32_t N_tiles, uint32_t ring_size, uint32_t grid_x, uint32_t grid_y);

// The cores (by index) that hand their running sums to each of a direction's senders: dealt round-robin, so the
// senders' loads differ by at most one core.
std::vector<std::vector<uint32_t>> assign_producers(uint32_t num_cores, uint32_t num_senders);
}  // namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async
