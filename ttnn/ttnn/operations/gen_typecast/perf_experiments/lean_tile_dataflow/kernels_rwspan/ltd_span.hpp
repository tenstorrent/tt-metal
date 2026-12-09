// lean_tile_dataflow: ONE contiguous transfer per tile covering every live byte (span of the live faces).
//   full tile -> [0, tile); bottom dead -> [0, hdr + 2 face); right dead -> [0, hdr + 3 face) (face 1 = padding rides
//   along); both -> [0, hdr + face). Moves padding face 1 of a right-dead tile (allowed: padding-in-ttnn §1 -- output
//   padding is not the op's contract; an input padding value only feeds an output padding position).
#pragma once
#include <cstdint>
#include "gen_typecast_tile_faces.hpp"
template <
    uint32_t tile_bytes,
    uint32_t hdr,
    uint32_t face,
    bool skip_r_possible,
    bool skip_b_possible,
    uint32_t Wt,
    uint32_t Ht,
    typename F>
FORCE_INLINE void ltd_span(const gen_faces::TilePos& tp, F&& fn) {
    const bool skip_r = skip_r_possible && (Wt == 1 || tp.col == Wt - 1);
    const bool skip_b = skip_b_possible && (Ht == 1 || tp.row == Ht - 1);
    if (skip_b) {
        fn(0u, skip_r ? hdr + face : hdr + 2 * face);
    } else {
        fn(0u, skip_r ? hdr + 3 * face : tile_bytes);
    }
}
