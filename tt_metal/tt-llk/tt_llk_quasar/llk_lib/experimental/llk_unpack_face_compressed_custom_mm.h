// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_template.h"
#include "ckernel_trisc_common.h"
#include "ckernel_vector.h"
#include "experimental/llk_compressed_custom_mm_common.h"
#include "experimental/llk_unpack_compressed_custom_mm.h"
#include "tt_t6_trisc_map.h"

#ifndef __riscv_vector
#error "llk_unpack_face_compressed_custom_mm.h pushes ARG FIFO entries with vector stores: build the unpack thread (TRISC0) with the vector extension"
#endif

// Unpack side of the face version of compressed_custom_mm, see experimental/llk_compressed_custom_mm_common.h.
//
// The operands go where they go in the tile version, llk_unpack_compressed_custom_mm.h. Here the Input1 buffer
// descriptor describes one 16x16 face, so an UNPACR0_TILE unpacks one face and a weight tile takes four of them,
// each with its own ARG FIFO entry. Math still gets a full four-face SrcA tile, so it is the math of the tile
// version.
//
// The four entries of a tile are 16 B of metadata, and a 16 B store to the start of the ARG mailbox pushes four
// entries. The RISC-V of the unpack thread has a vector unit, so it pushes the entries of a tile with one vector
// store.
//
// That RISC-V sets the pace of the op, and the execute loop is built around what its vector unit costs:
//   - A load of eight registers from L1 takes less than two loads of one, so the metadata is loaded for
//     COMPRESSED_FACE_MM_GROUP tiles at a time.
//   - A vsetvli holds back everything behind it until the loads in flight are done. The groups of a call therefore
//     run in one vector mode, four 32-bit elements in one register, in which a register is the four entries of a
//     tile. The entries are pushed with whole-register stores, which do not depend on the mode, so the tiles that do
//     not fill a group take one mode switch, for their load, and none after it.
//   - Nothing counts the free space of the ARG FIFO: a store into a full FIFO is held by the hardware until the
//     unpacker has taken four entries.
//
// The entries of a group stay in v0 - v7 from the load to the stores that push them, and the vector mode stays as
// the call set it. The compiler knows about neither: the vector code is assembly, because RVV intrinsics have no
// whole-register load or store. With them a group load needs LMUL 8 and the stores LMUL 1, the two mode switches per
// group this loop is built to avoid. Two things keep the registers and the mode safe:
//   - The loads name v0 - v7 as clobbered, so the compiler keeps no values of its own in them across a load.
//   - The execute call has nothing the compiler can turn into vector instructions behind the point where it sets the
//     mode: only counters, branches and Tensix instructions. Keep it that way, no copies of structs or arrays there.

// One metadata word, and one ARG FIFO entry, per face.
constexpr std::uint32_t COMPRESSED_FACE_MM_ENTRIES_PER_TILE = ckernel::trisc::NUM_FACES;

// Tiles per metadata load: a register holds the entries of one tile, and one load fills at most eight registers.
constexpr std::uint32_t COMPRESSED_FACE_MM_GROUP = 8;
// Not a number to tune: the execute loop is written out for the eight registers of one whole-register load.
static_assert(COMPRESSED_FACE_MM_GROUP == 8, "the face compressed_custom_mm execute loop is written out for groups of eight tiles");

// The size the execute loop needs a vector register to be: the four entries of one tile, 16 B (VLEN = 128). A group
// load fills whole registers and tile t of a group is taken from register t. With wider registers the load would read
// past the metadata of the group, and a register would hold the entries of more than one tile.
constexpr std::uint32_t COMPRESSED_FACE_MM_VECTOR_REGISTER_BYTES = COMPRESSED_FACE_MM_ENTRIES_PER_TILE * sizeof(std::uint32_t);

/**
 * @brief Initializes the unpacker for the face version of compressed matrix multiply: Input0 -> SrcB, Input1
 *        compressed per face -> SrcA.
 *
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB, values = 0 - 16.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA, values = 0 - 16. It must describe one 16x16 face. Its
 *        address and format are not used, the ARG FIFO supplies them for every face.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32].
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_init_ (T1); on the pack thread, pair with
 *       @ref _llk_pack_matmul_init_ (T2).
 * @note @ref _llk_unpack_face_compressed_custom_mm_ is the matching execute call on this thread.
 * @note The init leaves the UNPACR0 ARG FIFO on, as the init of the tile version does. Call
 *       @ref _llk_unpack_face_compressed_custom_mm_uninit_ after the last execute call and before the init of the next
 *       unpack op, and run no other unpack op in between.
 */
inline void _llk_unpack_face_compressed_custom_mm_init_(
    const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1, const ckernel::TensorShape src_b_shape)
{
    LLK_ASSERT(
        (ckernel::csr_read<ckernel::CSR::VLENB, false /*fence*/>() == COMPRESSED_FACE_MM_VECTOR_REGISTER_BYTES),
        "face compressed_custom_mm needs 16 B vector registers (VLEN = 128)");

    // What the init of the tile version does, with one UNPACR0_TILE per face instead of one per tile.
    _llk_unpack_compressed_custom_mm_init_common_<COMPRESSED_FACE_MM_ENTRIES_PER_TILE /*SRC_A_REPLAY_LEN*/>(buf_desc_id_0, buf_desc_id_1, src_b_shape);
}

/**
 * @brief Loads the metadata of COMPRESSED_FACE_MM_GROUP weight tiles into v0 - v7, the four entries of a tile per
 *        register.
 *
 * The load fills whole registers, whatever vector mode is set.
 *
 * @param group_meta: Address of the first metadata word of the group.
 */
TT_ALWAYS_INLINE void _llk_unpack_face_compressed_custom_mm_load_group_(const std::uint32_t* group_meta)
{
    asm volatile("vl8re32.v v0, (%[addr]) \n" : : [addr] "r"(group_meta) : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
}

/**
 * @brief Loads the metadata of the tiles that do not fill a group into v0 - v6, with one load that spans the
 *        registers.
 *
 * @param tail_meta: Address of the first metadata word of those tiles.
 * @note Call with the vector mode set to 32-bit elements, LMUL 8 and the number of words to load as the vector
 *       length.
 */
TT_ALWAYS_INLINE void _llk_unpack_face_compressed_custom_mm_load_tail_(const std::uint32_t* tail_meta)
{
    asm volatile("vle32.v v0, (%[addr]) \n" : : [addr] "r"(tail_meta) : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
}

/**
 * @brief Unpacks the weight tile whose four ARG FIFO entries are in vector register V, and the Input0 tile of its
 *        row in front of it when it is the first tile of the row.
 *
 * The row counter is passed and returned by value. That keeps it in a register: the compiler reloads everything it
 * holds in memory after a vector store.
 *
 * @tparam V: Vector register with the four entries of the tile, the stream address already added.
 * @param tiles_left_in_row: Weight tiles of the current row that are not unpacked yet, 0 when this tile starts a row.
 * @param ct_dim: Number of tiles in the column dimension of Input 1.
 * @return tiles_left_in_row for the next tile.
 */
template <vreg V>
TT_ALWAYS_INLINE std::uint32_t _llk_unpack_face_compressed_custom_mm_tile_(std::uint32_t tiles_left_in_row, const std::uint32_t ct_dim)
{
    if (tiles_left_in_row == 0)
    {
        ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
        tiles_left_in_row = ct_dim;
    }
    // The four UNPACR0_TILEs go first and wait in the unpacker for their entries.
    TTI_REPLAY(
        COMPRESSED_MM_UNPACK_SRC_A_REPLAY_IDX, COMPRESSED_FACE_MM_ENTRIES_PER_TILE, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    // A 16 B store to the start of the ARG mailbox pushes four entries. The store writes the whole register, whatever
    // vector mode is set.
    std::uint32_t* const arg_fifo_push_four = reinterpret_cast<std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE0);
    asm volatile("vs1r.v v%c[entries], (%[addr]) \n" : : [entries] "i"(static_cast<int>(V)), [addr] "r"(arg_fifo_push_four) : "memory");
    return tiles_left_in_row - 1;
}

/**
 * @brief Unpacks the tile in vector register V when the tail of a call has a tile there.
 *
 * Tile t of the tail has its entries in register t, so the tail has a tile in V when it is longer than the number of
 * the register.
 *
 * @tparam V: Vector register, see @ref _llk_unpack_face_compressed_custom_mm_tile_.
 * @param tail: Number of tiles in the tail.
 * @param tiles_left_in_row: See @ref _llk_unpack_face_compressed_custom_mm_tile_.
 * @param ct_dim: Number of tiles in the column dimension of Input 1.
 * @return tiles_left_in_row for the next tile.
 */
template <vreg V>
TT_ALWAYS_INLINE std::uint32_t _llk_unpack_face_compressed_custom_mm_tail_tile_(
    const std::uint32_t tail, const std::uint32_t tiles_left_in_row, const std::uint32_t ct_dim)
{
    if (tail > static_cast<std::uint32_t>(V))
    {
        return _llk_unpack_face_compressed_custom_mm_tile_<V>(tiles_left_in_row, ct_dim);
    }
    return tiles_left_in_row;
}

/**
 * @brief Unpacks operands for the face version of compressed matrix multiply for one Input0 tile-row: Input0
 *        [1, kt_dim] -> SrcB, Input1 [kt_dim, ct_dim] -> SrcA.
 *
 * For every k, unpacks Input0 tile k once and then the ct_dim weight tiles of row k, each of them face by face. A
 * zero face is unpacked like any other, from the face of zeros its metadata word points at.
 *
 * @param base_address_in1: L1 address of the compressed weight stream, in 16 B units (L1_ADDRESS()).
 * @param base_address_meta: Word-aligned byte address of the metadata, four words per weight tile. Not L1_ADDRESS():
 *        the RISC-V reads it.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1. The output must fit one Dest section.
 * @param start_l1_tile_idx_0: Start software-tile index into the Input 0/SrcB L1 buffer. In the units of the source
 *        counter, 2 per tile for a two-face tile and 1 per [32, 32] tile, it must stay below 2^18.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32]: the one the init was called with.
 * @note Call @ref _llk_unpack_face_compressed_custom_mm_init_ before this function. Until
 *       @ref _llk_unpack_face_compressed_custom_mm_uninit_ only the executes of this op may issue unpack instructions.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_ with the same kt_dim and ct_dim.
 */
inline void _llk_unpack_face_compressed_custom_mm_(
    const std::uint32_t base_address_in1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const ckernel::TensorShape src_b_shape)
{
    // The argument checks and the unpacker counters are those of the tile version.
    _llk_unpack_compressed_custom_mm_execute_common_(base_address_in1, base_address_meta, kt_dim, ct_dim, start_l1_tile_idx_0, src_b_shape);

    const std::uint32_t* const meta   = reinterpret_cast<const std::uint32_t*>(base_address_meta);
    const std::uint32_t num_tiles     = kt_dim * ct_dim;
    const std::int32_t stream_address = static_cast<std::int32_t>(base_address_in1);

    // The vector mode of the groups. It is set here and not in init: the compiler uses the vector unit for its own
    // code, so the mode does not survive from one call to the next.
    (void)vsetvl<vdatasz::E32, vregmult::M1, COMPRESSED_FACE_MM_ENTRIES_PER_TILE /*appn_vec_len*/>();

    // The stream address turns a metadata word into an ARG FIFO entry, so it is added to every register of a group
    // before the first one is stored. An L1 address in 16 B units fits in 18 bits, so the sum cannot carry into the
    // format field. A register is a template argument, so the eight tiles of a group are written out.
    // One add over all eight registers (LMUL 8) would be fewer instructions, but it was measured slower than the
    // eight adds: the first tile then waits for the add of the whole group.
    // The load of a group is issued when the tiles of the group before it have been pushed. Issuing it a group
    // earlier, into v8 - v15 while those tiles are pushed, was measured too and is not faster.
    std::uint32_t tiles_left_in_row = 0;
    std::uint32_t i                 = 0;
    for (; i + COMPRESSED_FACE_MM_GROUP <= num_tiles; i += COMPRESSED_FACE_MM_GROUP)
    {
        _llk_unpack_face_compressed_custom_mm_load_group_(meta + i * COMPRESSED_FACE_MM_ENTRIES_PER_TILE /*group_meta*/);
        vector_add<vreg::V0, vreg::V0>(stream_address);
        vector_add<vreg::V1, vreg::V1>(stream_address);
        vector_add<vreg::V2, vreg::V2>(stream_address);
        vector_add<vreg::V3, vreg::V3>(stream_address);
        vector_add<vreg::V4, vreg::V4>(stream_address);
        vector_add<vreg::V5, vreg::V5>(stream_address);
        vector_add<vreg::V6, vreg::V6>(stream_address);
        vector_add<vreg::V7, vreg::V7>(stream_address);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V0>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V1>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V2>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V3>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V4>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V5>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V6>(tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tile_<vreg::V7>(tiles_left_in_row, ct_dim);
    }
    if (i < num_tiles)
    {
        // The tiles that do not fill a group. Their words are loaded with one load of exactly that many elements,
        // so that nothing behind the metadata is read. It spans several registers, which takes the one mode switch
        // of the call. The add runs in that mode over all of them, and the stores push whole registers, so the mode
        // is not switched back.
        const std::uint32_t tail = num_tiles - i;
        (void)vsetvl<vdatasz::E32, vregmult::M8>(tail * COMPRESSED_FACE_MM_ENTRIES_PER_TILE /*appn_vec_len*/);
        _llk_unpack_face_compressed_custom_mm_load_tail_(meta + i * COMPRESSED_FACE_MM_ENTRIES_PER_TILE /*tail_meta*/);
        vector_add<vreg::V0, vreg::V0>(stream_address);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V0>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V1>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V2>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V3>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V4>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V5>(tail, tiles_left_in_row, ct_dim);
        tiles_left_in_row = _llk_unpack_face_compressed_custom_mm_tail_tile_<vreg::V6>(tail, tiles_left_in_row, ct_dim);
    }
}

/**
 * @brief Unpacks operands for the face version of compressed matrix multiply for rt_dim Input0 tile-rows: Input0
 *        [rt_dim, kt_dim] -> SrcB, and Input1 [kt_dim, ct_dim] -> SrcA once per tile-row.
 *
 * Runs the execute for one tile-row once per row, so every row is a pass over the weight tiles of the call and
 * their metadata. Like a call of that execute, a row sets the vector mode of its groups at its start and has one
 * mode switch for the tiles that do not fill a group.
 *
 * @param base_address_in1: L1 address of the compressed weight stream, in 16 B units (L1_ADDRESS()).
 * @param base_address_meta: Word-aligned byte address of the metadata, four words per weight tile. Not L1_ADDRESS():
 *        the RISC-V reads it.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1.
 * @param start_l1_tile_idx_0: Start software-tile index of the first tile-row in the Input 0/SrcB L1 buffer. The
 *        start of every tile-row, start_l1_tile_idx_0 + r * row_stride_tiles_0, has the bound that the execute for
 *        one tile-row gives for its start index.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32]: the one the init was called with.
 * @param rt_dim: Number of Input 0 tile-rows, values >= 1. The rt_dim * ct_dim output tiles must fit one Dest section.
 * @param row_stride_tiles_0: Distance from one tile-row to the next in the Input 0/SrcB L1 buffer, in software tiles,
 *        see the @ref _llk_unpack_compressed_custom_mm_ that takes rt_dim. Values below 2^18.
 * @note Call @ref _llk_unpack_face_compressed_custom_mm_init_ before this function. Until
 *       @ref _llk_unpack_face_compressed_custom_mm_uninit_ only the executes of this op may issue unpack instructions.
 * @note On the math thread, pair with the @ref _llk_math_compressed_custom_mm_ that takes rt_dim, with the same
 *       rt_dim, kt_dim and ct_dim. With rt_dim = 1 this function does what the execute for one tile-row does, so
 *       the math execute for one tile-row pairs with it as well.
 */
inline void _llk_unpack_face_compressed_custom_mm_(
    const std::uint32_t base_address_in1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const ckernel::TensorShape src_b_shape,
    const std::uint32_t rt_dim,
    const std::uint32_t row_stride_tiles_0)
{
    const auto execute_row = [&](const std::uint32_t row_start_l1_tile_idx_0) __attribute__((always_inline))
    {
        _llk_unpack_face_compressed_custom_mm_(
            base_address_in1, base_address_meta, kt_dim, ct_dim, row_start_l1_tile_idx_0 /*start_l1_tile_idx_0*/, src_b_shape);
    };
    // The row loop both versions share: it holds the asserts on rt_dim and on the stride.
    _llk_unpack_compressed_custom_mm_rt_dim_loop_(start_l1_tile_idx_0, rt_dim, row_stride_tiles_0, execute_row);
}

/**
 * @brief Turns the UNPACR0 ARG FIFO back off, so that later ops unpack from their buffer descriptors again.
 *
 * Without this call a later op hangs, see @ref _llk_unpack_compressed_custom_mm_uninit_.
 *
 * @note Call after the last @ref _llk_unpack_face_compressed_custom_mm_, then call the next unpack op's init.
 */
inline void _llk_unpack_face_compressed_custom_mm_uninit_()
{
    _llk_unpack_compressed_custom_mm_uninit_();
}
