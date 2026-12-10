// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime broadcast_resident_operand (broadcast "over_h", "over_w", "over_hw", "over_leading"): the block walk
// the reader, the NEOs and the writer share, so the three agree on every block's shape (add_program_artifacts.py,
// _broadcast_artifacts), and the operand roles.
//
// Tile space of the result: (image, h_tile, w_tile). A unit is one tile-row segment of chunk_tiles (wc) tiles,
// numbered u = ((image * n_chunks) + chunk) * Ht + h_tile. A cluster's units [start_unit, start_unit + num_units)
// fall into blocks: one per run of units of one (image, chunk), `rows` tile-rows x wc tiles. Images of the
// operands: the leading dims of the result are merged into MAX_IMAGE_DIMS groups (host: broadcast_geometry); result
// image i, written in the mixed radix of the group extents as digits (d_0, ..., d_5), is image sum(d_k * s_k) of an
// operand (s_k = 0 on a group the operand broadcasts).
//
// Roles (CT args a_role / b_role; the host binds the larger role to tensor parameter "a"): an operand is FULL (the
// result's H and W), ROW ([..., 1, W]), COL ([..., H, 1]) or SCALAR ([..., 1, 1]). The bound pairs are (FULL, FULL),
// (FULL, ROW), (FULL, COL), (FULL, SCALAR) and (COL, ROW).
//
// Common runtime args read here: Ht, n_chunks, chunk_tiles; the reader reads the image walk (img_e1.., the
// per-operand strides a_img_s0.. / b_img_s0.., IMAGE_DIMS groups) into ImageWalk.

#pragma once

#include <cstdint>

namespace add_broadcast {

enum Role : uint32_t { FULL = 0, ROW = 1, COL = 2, SCALAR = 3 };

struct Block {
    uint32_t image;  // image of the result
    uint32_t col0;   // first w_tile of the chunk
    uint32_t ht0;    // first h_tile of the block
    uint32_t rows;   // tile-rows of the block
};

// Regime broadcast_resident_operand, resident across images (define ADD_RESIDENT_IMAGES, host knob RESIDENT_IMAGES):
// two FULL operands, one of which (y, bound to cb_b_tiles) is broadcast over a leading-dim group g of extent
// res_rows (common runtime arg). The host moves g innermost in the image walk, so result image = image' * res_rows
// + digit of g, and numbers the units u = ((image' * Ht + h) * n_chunks + chunk) * res_rows + digit: a block is a
// run of up to res_rows images at one (h, chunk) that share y's chunk_tiles-tile segment of row h. y is held for the
// block like a ROW slice (the compute sees b_role ROW: grid(images, chunk_tiles / C), InputTileMapping::Row), the
// other operand and the result step one image per row of the block.
#if defined(ADD_RESIDENT_IMAGES)
constexpr bool RESIDENT_IMAGES = true;
#define ADD_RES_ROWS() get_arg(args::res_rows)
#else
constexpr bool RESIDENT_IMAGES = false;
#define ADD_RES_ROWS() 1u
#endif

// Calls f(Block) for each block of the unit range, in unit order. Block.image is the result image of the block's
// first row (in the walk's group order) and Block.ht0 its h_tile; row i is image + i, h_tile ht0 with
// RESIDENT_IMAGES, else image, h_tile ht0 + i.
template <class F>
inline void for_each_block(
    uint32_t start_unit,
    uint32_t num_units,
    uint32_t Ht,
    uint32_t n_chunks,
    uint32_t chunk_tiles,
    [[maybe_unused]] uint32_t res_rows,
    F&& f) {
    if constexpr (RESIDENT_IMAGES) {
        uint32_t d = start_unit % res_rows;
        uint32_t rest = start_unit / res_rows;
        uint32_t chunk = rest % n_chunks;
        rest /= n_chunks;
        uint32_t ht = rest % Ht;
        uint32_t image = rest / Ht;  // image' : the result image with g's digit taken out
        for (uint32_t left = num_units; left > 0;) {
            const uint32_t rows = res_rows - d < left ? res_rows - d : left;
            f(Block{image * res_rows + d, chunk * chunk_tiles, ht, rows});
            left -= rows;
            d = 0;
            if (++chunk == n_chunks) {
                chunk = 0;
                if (++ht == Ht) {
                    ht = 0;
                    ++image;
                }
            }
        }
    } else {
        uint32_t ht = start_unit % Ht;
        const uint32_t rest = start_unit / Ht;
        uint32_t chunk = rest % n_chunks;
        uint32_t image = rest / n_chunks;
        for (uint32_t left = num_units; left > 0;) {
            const uint32_t rows = Ht - ht < left ? Ht - ht : left;
            f(Block{image, chunk * chunk_tiles, ht, rows});
            left -= rows;
            ht = 0;
            if (++chunk == n_chunks) {
                chunk = 0;
                ++image;
            }
        }
    }
}

// Leading-dim groups of the image walk: the op broadcasts within the last six dims (the host's MAX_IMAGE_DIMS,
// passed as ADD_MAX_IMAGE_DIMS so the two cannot drift). A call walks only the groups its shapes have: IMAGE_DIMS
// (define ADD_IMAGE_DIMS, 1..MAX_IMAGE_DIMS; the host's image_walk_args()), so a kernel loads 2 * IMAGE_DIMS - 1
// walk args per operand and divides only by real extents (loading the six padded groups would delay the reader's
// first read).
constexpr uint32_t MAX_IMAGE_DIMS = 6;
#if defined(ADD_MAX_IMAGE_DIMS)
static_assert(ADD_MAX_IMAGE_DIMS == MAX_IMAGE_DIMS, "add: host and kernel disagree on the image walk's group count");
#endif
#if !defined(ADD_IMAGE_DIMS)
#define ADD_IMAGE_DIMS 1
#endif
constexpr uint32_t IMAGE_DIMS = ADD_IMAGE_DIMS;
static_assert(IMAGE_DIMS >= 1 && IMAGE_DIMS <= MAX_IMAGE_DIMS, "add: image walk of 1..MAX_IMAGE_DIMS groups");

// One operand's image walk: the group extents (extent[0], the outermost, is implied by the image count and unused)
// and the operand's stride per group.
struct ImageWalk {
    uint32_t extent[IMAGE_DIMS];
    uint32_t stride[IMAGE_DIMS];

    // Image of the operand for result image `image`: its mixed-radix digits, innermost first, times the strides.
    uint32_t operand_image(uint32_t image) const {
        uint32_t img = 0;
        for (uint32_t d = IMAGE_DIMS - 1; d > 0; --d) {
            img += (image % extent[d]) * stride[d];
            image /= extent[d];
        }
        return img + image * stride[0];
    }

    // Image and h_tile of the operand for row i of block `blk` (see for_each_block): with RESIDENT_IMAGES the rows
    // step the innermost group, whose stride is stride[IMAGE_DIMS - 1].
    uint32_t row_image(uint32_t first, uint32_t i) const {
        return RESIDENT_IMAGES ? first + i * stride[IMAGE_DIMS - 1] : first;
    }
};

inline uint32_t row_h(uint32_t ht0, uint32_t i) { return RESIDENT_IMAGES ? ht0 : ht0 + i; }

// Loads group d (d >= 1) of operand `op`'s walk `w`; ADD_WALK_G<d> expands to it only where the call has group d,
// so a kernel never names an arg the host did not pass.
#define ADD_WALK_GROUP(d, w, op)                          \
    w.extent[d] = get_arg(args::img_e##d);                \
    w.stride[d] = get_arg(args::op##_img_s##d);
#if ADD_IMAGE_DIMS > 1
#define ADD_WALK_G1(w, op) ADD_WALK_GROUP(1, w, op)
#else
#define ADD_WALK_G1(w, op)
#endif
#if ADD_IMAGE_DIMS > 2
#define ADD_WALK_G2(w, op) ADD_WALK_GROUP(2, w, op)
#else
#define ADD_WALK_G2(w, op)
#endif
#if ADD_IMAGE_DIMS > 3
#define ADD_WALK_G3(w, op) ADD_WALK_GROUP(3, w, op)
#else
#define ADD_WALK_G3(w, op)
#endif
#if ADD_IMAGE_DIMS > 4
#define ADD_WALK_G4(w, op) ADD_WALK_GROUP(4, w, op)
#else
#define ADD_WALK_G4(w, op)
#endif
#if ADD_IMAGE_DIMS > 5
#define ADD_WALK_G5(w, op) ADD_WALK_GROUP(5, w, op)
#else
#define ADD_WALK_G5(w, op)
#endif

// Declares `w`, the ImageWalk of operand `op` (a or b), from the common runtime args of the kernel that expands it:
// img_e1..img_e<IMAGE_DIMS-1> and op_img_s0..op_img_s<IMAGE_DIMS-1>.
#define ADD_IMAGE_WALK(w, op)                              \
    add_broadcast::ImageWalk w{};                          \
    w.stride[0] = get_arg(args::op##_img_s0);              \
    ADD_WALK_G1(w, op) ADD_WALK_G2(w, op) ADD_WALK_G3(w, op) ADD_WALK_G4(w, op) ADD_WALK_G5(w, op)

// Page of the operand tile that result tile (h, w) of operand image `img` reads, for an operand of role `role`
// (its own tile grid: Ht x Wt, 1 x Wt, Ht x 1 or 1 x 1 tiles per image).
template <uint32_t role>
inline uint32_t operand_page(uint32_t img, uint32_t h, uint32_t w, uint32_t Ht, uint32_t Wt) {
    if constexpr (role == FULL) {
        return (img * Ht + h) * Wt + w;
    } else if constexpr (role == ROW) {
        return img * Wt + w;
    } else if constexpr (role == COL) {
        return img * Ht + h;
    } else {
        return img;
    }
}

}  // namespace add_broadcast
