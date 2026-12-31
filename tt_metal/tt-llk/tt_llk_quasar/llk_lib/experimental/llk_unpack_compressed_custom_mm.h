// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_template.h"
#include "experimental/llk_compressed_custom_mm_common.h"
#include "llk_memory_checks.h"
#include "llk_unpack_common.h"
#include "llk_unpack_matmul.h"
#include "tt_t6_trisc_map.h"

// Unpack side of compressed_custom_mm, see experimental/llk_compressed_custom_mm_common.h.
//
// As in llk_unpack_matmul.h, Input0 goes to SrcB through UNPACR1 and Input1 (the weights) to SrcA through UNPACR0.
// The weight tiles differ in format and size, so UNPACR0 runs with its ARG FIFO in mode 1: for every stored tile
// the RISC-V pushes one entry with the tile's L1 address and format, and the UNPACR0_TILE that unpacks the tile
// waits for that entry. A zero tile has no data in L1, so SrcA is cleared for it instead.
//
// Replay buffer:
//   [0, n)       n x UNPACR0_TILE, one weight tile -> SrcA. n is 1 here and the number of faces in the face version,
//                llk_unpack_face_compressed_custom_mm.h. The inits of both call the same function for it.
//   [n, n + len) one Input0 tile -> SrcB, run by the MOP

constexpr std::uint32_t COMPRESSED_MM_UNPACK_SRC_A_REPLAY_IDX = 0;
constexpr std::uint32_t COMPRESSED_MM_UNPACK_SRC_A_REPLAY_LEN = 1;

// ARG FIFO mode in which every entry holds the L1 address and the format for one unpack instruction.
constexpr std::uint32_t COMPRESSED_MM_ARG_FIFO_MODE = 1;
// Number of weight tiles whose metadata words the execute loop loads before it uses the first of them.
constexpr std::uint32_t COMPRESSED_MM_GROUP = 8;

// Byte offset in the ARG mailbox of an unpacker. A store at offset 16 * n pushes 4 - n entries, so the store at this
// offset pushes exactly one.
constexpr std::uint32_t COMPRESSED_MM_ARG_MAILBOX_PUSH_ONE_ENTRY_OFFSET = 0x30;

/**
 * @brief Turns the UNPACR0 ARG FIFO on in mode 1 (L1 address and format per instruction), or back off.
 *
 * @tparam ENABLE: true to turn the ARG FIFO on, false to turn it off.
 * @note The RISC-V does not have to wait for the enable to land before it pushes entries. The FIFO takes a store
 *       whether it is on or off, and the UNPACR0_TILEs that take the entries are behind the enable in the instruction
 *       stream.
 * @note Turning the FIFO off and on again keeps the entries that are queued in it. The op can therefore be called
 *       again right after its uninit, even when the new call pushes entries before the disable of the old one has
 *       landed.
 * @note Nothing stalls in front of the two writes. They are RMWCIB instructions, which the hardware runs in order
 *       with the UNPACR0 instructions issued before them, so those still see the mode they were issued in.
 */
template <bool ENABLE>
inline void _llk_unpack_compressed_custom_mm_arg_fifo_cfg_()
{
    ckernel::cfg_rmw(THCON_UNPACKER0_REG0_ENABLE_ARG_FIFO_RMW, ENABLE /*val*/);
    ckernel::cfg_rmw(THCON_UNPACKER0_REG0_ARG_FIFO_MODE_RMW, ENABLE ? COMPRESSED_MM_ARG_FIFO_MODE : 0 /*val*/);
}

/**
 * @brief The init that the tile version and the face version of compressed matrix multiply share.
 *
 * The two versions differ in how many UNPACR0_TILE instructions fill SrcA with one weight tile.
 *
 * @tparam SRC_A_REPLAY_LEN: Number of those instructions, each with its own ARG FIFO entry, values = <1/NUM_FACES>:
 *         one for the tile, or one for each of its faces.
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB, values = 0 - 16.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA, values = 0 - 16. It must describe what one of those
 *        instructions unpacks, a full 32x32 tile or one 16x16 face. Its address and format are not used, the ARG FIFO
 *        supplies them.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32].
 * @note Not an init to call from a kernel: every execute pushes the number of entries per tile that its own init
 *       recorded instructions for. Call @ref _llk_unpack_compressed_custom_mm_init_ or
 *       @ref _llk_unpack_face_compressed_custom_mm_init_.
 */
template <std::uint32_t SRC_A_REPLAY_LEN>
inline void _llk_unpack_compressed_custom_mm_init_common_(
    const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1, const ckernel::TensorShape src_b_shape)
{
    static_assert(
        SRC_A_REPLAY_LEN == COMPRESSED_MM_UNPACK_SRC_A_REPLAY_LEN || SRC_A_REPLAY_LEN == ckernel::trisc::NUM_FACES,
        "a weight tile is unpacked as one tile or as its four faces");
    LLK_ASSERT(
        _llk_compressed_custom_mm_is_valid_src_b_shape_(src_b_shape), "compressed_custom_mm supports in0 tile shapes [{1, 2, 4, 8, 16}, 32] and [32, 32] only");

    _llk_unpack_compressed_custom_mm_arg_fifo_cfg_<true /*ENABLE*/>();
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0 /*val*/);
    ckernel::cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0 /*val*/);
    // Neither operand is transposed, whatever the op before left set.
    ckernel::cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0 /*val*/);
    ckernel::cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0 /*val*/);

    ckernel::load_replay_buf<COMPRESSED_MM_UNPACK_SRC_A_REPLAY_IDX, SRC_A_REPLAY_LEN>(
        [buf_desc_id_1]
        {
            // Src_Tile_Idx is not used: the address comes from the ARG FIFO. The unpacks fill consecutive Dst tiles of
            // the descriptor's size, and the last one hands SrcA to math.
            for (std::uint32_t dst_tile = 0; dst_tile < SRC_A_REPLAY_LEN; dst_tile++)
            {
                TT_UNPACR0_TILE(dst_tile, 0 /*Src_Tile_Idx*/, buf_desc_id_1, dst_tile == SRC_A_REPLAY_LEN - 1 /*SetDatValid*/);
            }
        });

    // Every run of this replay unpacks the next Input0 tile.
    constexpr std::uint32_t SRC_B_REPLAY_IDX = COMPRESSED_MM_UNPACK_SRC_A_REPLAY_IDX + SRC_A_REPLAY_LEN;
    const std::uint32_t src_b_replay_len =
        _llk_unpack_matmul_load_tile_replay_<ckernel::p_unpacr::UNP_B>(SRC_B_REPLAY_IDX, buf_desc_id_0, src_b_shape, true /*advance_to_next_tile*/);

    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    constexpr std::uint32_t MOP_INNER_LOOP = 1;
    ckernel::ckernel_template temp(
        MOP_OUTER_LOOP,
        MOP_INNER_LOOP,
        TT_OP_REPLAY(SRC_B_REPLAY_IDX, src_b_replay_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    temp.program_bank0_sw_cntl(ckernel::instrn_buffer);
}

/**
 * @brief Initializes the unpacker for compressed matrix multiply: Input0 -> SrcB, compressed Input1 -> SrcA.
 *
 * @param buf_desc_id_0: Buffer descriptor ID for Input 0/SrcB, values = 0 - 16.
 * @param buf_desc_id_1: Buffer descriptor ID for Input 1/SrcA, values = 0 - 16. It must describe a full 32x32 tile.
 *        Its address and format are not used, the ARG FIFO supplies them for every tile.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32].
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_init_ (T1); on the pack thread, pair with
 *       @ref _llk_pack_matmul_init_ (T2).
 * @note @ref _llk_unpack_compressed_custom_mm_ is the matching execute call on this thread.
 * @note The init leaves the UNPACR0 ARG FIFO on, and no other init turns it off. Call
 *       @ref _llk_unpack_compressed_custom_mm_uninit_ after the last execute call and before the init of the next
 *       unpack op, and run no other unpack op in between. The uninit says what happens otherwise.
 */
inline void _llk_unpack_compressed_custom_mm_init_(const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1, const ckernel::TensorShape src_b_shape)
{
    _llk_unpack_compressed_custom_mm_init_common_<COMPRESSED_MM_UNPACK_SRC_A_REPLAY_LEN>(buf_desc_id_0, buf_desc_id_1, src_b_shape);
}

/**
 * @brief The start of the execute that the tile version and the face version of compressed matrix multiply share:
 *        it checks the arguments and sets the counters of both unpackers.
 *
 * @param base_address_in1: L1 address of the compressed weight stream, in 16 B units (L1_ADDRESS()).
 * @param base_address_meta: Word-aligned byte address of the metadata, which the RISC-V reads as 32-bit words.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1.
 * @param start_l1_tile_idx_0: Start software-tile index into the Input 0/SrcB L1 buffer. In the units of the source
 *        counter, 2 per tile for a two-face tile and 1 per [32, 32] tile, it must stay below 2^18.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32]: the one the init was called with.
 * @note Not an execute to call from a kernel. Call @ref _llk_unpack_compressed_custom_mm_ or
 *       @ref _llk_unpack_face_compressed_custom_mm_.
 */
TT_ALWAYS_INLINE void _llk_unpack_compressed_custom_mm_execute_common_(
    const std::uint32_t base_address_in1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const ckernel::TensorShape src_b_shape)
{
    LLK_ASSERT(kt_dim >= 1 && ct_dim >= 1, "compressed_custom_mm: kt_dim and ct_dim must be at least 1");
    // The stream address is added to the metadata word of every stored tile, and in the face version to the word of
    // every face, so a stream that starts past the end of L1 can carry into the format field of the entry. Only the
    // upper bound of is_valid_L1_address() is checked: its lower bound is the end of the L1 the firmware reserves, and
    // a kernel that runs without that firmware, as the LLK tests do, has its buffers below it.
    LLK_ASSERT(base_address_in1 < ckernel::L1_REGION_END, "compressed_custom_mm: base_address_in1 must be an L1 address in 16 B units");
    // The RISC-V loads the metadata as 32-bit words: one at a time in the tile version, as the elements of its vector
    // loads in the face version.
    LLK_ASSERT(base_address_meta % sizeof(std::uint32_t) == 0, "compressed_custom_mm: base_address_meta must be a word-aligned byte address");
    // The start tile index below is scaled by what the source counter counts for this shape, so a shape the init does
    // not take would start Input0 at the wrong place.
    LLK_ASSERT(
        _llk_compressed_custom_mm_is_valid_src_b_shape_(src_b_shape), "compressed_custom_mm supports in0 tile shapes [{1, 2, 4, 8, 16}, 32] and [32, 32] only");
    // SET_SRC_TILE_FACE_ROW_IDX takes the scaled start tile index in an 18-bit Value field that the macro does not
    // mask, so a larger index would carry into EngineSel and set a counter of another unpacker. The unscaled index is
    // compared as well, so that the product cannot wrap past the check.
    LLK_ASSERT(
        start_l1_tile_idx_0 < ckernel::trisc::TILE_SEL_IDX_LIMIT &&
            start_l1_tile_idx_0 * _llk_unpack_matmul_src_tile_scale_(src_b_shape) < ckernel::trisc::TILE_SEL_IDX_LIMIT,
        "compressed_custom_mm: scaled start_l1_tile_idx_0 exceeds the 18-bit SET_SRC_TILE_FACE_ROW_IDX value field");

    // A weight tile always unpacks to Dst tile 0, and in the face version its faces to Dst tiles 0 - 3, from the
    // addresses the ARG FIFO gives. The unpacker still adds its face and row counters on both sides, so every counter
    // of UNPACR0 is cleared and none is left to the op before.
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_A, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_A, 0 /*Value*/);
    // The same for UNPACR1: the Input0 replay only sets its Dst tile counter, and the unpacker adds its face and row
    // counters as well.
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    // Input0 starts from tile start_l1_tile_idx_0 of its buffer. The source counter counts the faces of a two-face
    // Input0 tile and whole [32, 32] tiles, so the index is scaled as in _llk_unpack_matmul_.
    TT_SET_SRC_TILE_FACE_ROW_IDX(
        ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, start_l1_tile_idx_0 * _llk_unpack_matmul_src_tile_scale_(src_b_shape) /*Value*/);
}

/**
 * @brief Unpacks operands for compressed matrix multiply for one Input0 tile-row: Input0 [1, kt_dim] -> SrcB, Input1
 *        [kt_dim, ct_dim] -> SrcA.
 *
 * For every k, unpacks Input0 tile k once and then the ct_dim weight tiles of row k. A zero weight tile is not read
 * from L1, SrcA is cleared for it instead.
 *
 * @param base_address_in1: L1 address of the compressed weight stream, in 16 B units (L1_ADDRESS()).
 * @param base_address_meta: Word-aligned byte address of the metadata, one word per weight tile. Not L1_ADDRESS():
 *        the RISC-V reads it.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1. The output must fit one Dest section.
 * @param start_l1_tile_idx_0: Start software-tile index into the Input 0/SrcB L1 buffer. In the units of the source
 *        counter, 2 per tile for a two-face tile and 1 per [32, 32] tile, it must stay below 2^18.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32]: the one the init was called with.
 * @note Call @ref _llk_unpack_compressed_custom_mm_init_ before this function. Until
 *       @ref _llk_unpack_compressed_custom_mm_uninit_ only the executes of this op may issue unpack instructions.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_ with the same kt_dim and ct_dim.
 */
inline void _llk_unpack_compressed_custom_mm_(
    const std::uint32_t base_address_in1,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t start_l1_tile_idx_0,
    const ckernel::TensorShape src_b_shape)
{
    _llk_unpack_compressed_custom_mm_execute_common_(base_address_in1, base_address_meta, kt_dim, ct_dim, start_l1_tile_idx_0, src_b_shape);

    const std::uint32_t* const meta = reinterpret_cast<const std::uint32_t*>(base_address_meta);
    const std::uint32_t num_tiles   = kt_dim * ct_dim;
    // A store to this address pushes one entry into the UNPACR0 ARG FIFO.
    volatile std::uint32_t* const arg_fifo_push =
        reinterpret_cast<volatile std::uint32_t*>(UNPACKER_ARG_MAILBOX_BASE0 + COMPRESSED_MM_ARG_MAILBOX_PUSH_ONE_ENTRY_OFFSET);

    const auto unpack_src_a = [&](const std::uint32_t entry) __attribute__((always_inline))
    {
        // Zero tiles are the rare case, so the stored tile gets the fall-through path.
        if (__builtin_expect(_llk_compressed_custom_mm_is_zero_tile_(entry), 0 /*c*/))
        {
            // Nothing to read from L1: give math a zeroed SrcA bank. Like an unpack, the clear waits for the bank it
            // writes, so it does not have to wait for math to finish the previous tile.
            // The clear leaves the format tag of the bank as it was (TEN-4935). The multiply still reads zeros when an
            // earlier op left the bank tagged as packed 2x, so the bank does not have to be retagged first.
            TTI_UNPACR_NOP(
                ckernel::p_unpacr::UNP_A,
                1 /*Set_Dvalid*/,
                ckernel::p_unpacr::UNP_STALL_UNP_WR,
                0 /*Bank_Clr_Ctrl*/,
                ckernel::p_unpacr::UNP_CLRSRC_ZERO,
                ckernel::p_unpacr::UNP_CLRSRC);
        }
        else
        {
            // The UNPACR0_TILE goes first and waits in the unpacker for its entry.
            TTI_REPLAY(
                COMPRESSED_MM_UNPACK_SRC_A_REPLAY_IDX,
                COMPRESSED_MM_UNPACK_SRC_A_REPLAY_LEN,
                0 /*last*/,
                0 /*set_mutex*/,
                0 /*execute_while_loading*/,
                0 /*load_mode*/);
            // The tile lies in L1, so the sum is an L1 address in 16 B units: it fits in 18 bits and cannot carry into
            // the format field.
            *arg_fifo_push = entry + base_address_in1;
        }
    };

    // Unpacks one weight tile, and Input0 tile k in front of the first weight tile of row k.
    std::uint32_t c        = 0;
    const auto unpack_tile = [&](const std::uint32_t entry) __attribute__((always_inline))
    {
        if (ct_dim == 1)
        {
            // Every tile starts a row, so there is nothing to count.
            ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
        }
        else
        {
            if (c == 0)
            {
                ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
            }
            if (++c == ct_dim)
            {
                c = 0;
            }
        }
        unpack_src_a(entry);
    };

    // Tiles are taken in groups of COMPRESSED_MM_GROUP: the metadata words of a group are loaded back to back before
    // any of them is used. That is faster than loading and using one word at a time, where every tile waits for its
    // load from L1.
    //
    // Nothing here waits for space in the ARG FIFO: the hardware holds a store into a full FIFO until the unpacker
    // has taken an entry.
    std::uint32_t i = 0;
    for (; i + COMPRESSED_MM_GROUP <= num_tiles; i += COMPRESSED_MM_GROUP)
    {
        std::uint32_t entries[COMPRESSED_MM_GROUP];
        for (std::uint32_t j = 0; j < COMPRESSED_MM_GROUP; j++)
        {
            entries[j] = meta[i + j];
        }
        for (std::uint32_t j = 0; j < COMPRESSED_MM_GROUP; j++)
        {
            unpack_tile(entries[j]);
        }
    }
    // The tiles that do not fill a group, fewer than COMPRESSED_MM_GROUP per call, take one word at a time. Loading
    // each word one tile ahead of its use was measured and did not make the call faster: it gains a little when
    // ct_dim > 1 and loses a little when ct_dim == 1, where the Input0 unpack already sits between the load of a word
    // and its use.
    for (; i < num_tiles; i++)
    {
        unpack_tile(meta[i]);
    }
}

/**
 * @brief The row loop that the executes with rt_dim of the tile version and of the face version share: it checks
 *        rt_dim and the row stride and runs the execute for one tile-row once per Input0 tile-row.
 *
 * @tparam ExecuteRow: Callable that takes the start software-tile index of one tile-row in the Input 0/SrcB L1 buffer.
 * @param start_l1_tile_idx_0: Start software-tile index of the first tile-row in the Input 0/SrcB L1 buffer.
 * @param rt_dim: Number of Input 0 tile-rows, values >= 1.
 * @param row_stride_tiles_0: Distance from one tile-row to the next in the Input 0/SrcB L1 buffer, in software tiles.
 *        Values below 2^18.
 * @param execute_row: Runs the execute for one tile-row from the start tile index it is given. Called once per
 *        tile-row, with start_l1_tile_idx_0 + r * row_stride_tiles_0 for row r.
 * @note Not an execute to call from a kernel. Call the @ref _llk_unpack_compressed_custom_mm_ or the
 *       @ref _llk_unpack_face_compressed_custom_mm_ that takes rt_dim.
 */
template <typename ExecuteRow>
TT_ALWAYS_INLINE void _llk_unpack_compressed_custom_mm_rt_dim_loop_(
    const std::uint32_t start_l1_tile_idx_0, const std::uint32_t rt_dim, const std::uint32_t row_stride_tiles_0, const ExecuteRow& execute_row)
{
    LLK_ASSERT(rt_dim >= 1, "compressed_custom_mm: rt_dim must be at least 1");
    // The execute for one tile-row checks the start tile of its row against the 18-bit field of the counter before
    // the stride is added for the next row. With a stride below the same limit that sum cannot wrap past the check.
    LLK_ASSERT(
        row_stride_tiles_0 < ckernel::trisc::TILE_SEL_IDX_LIMIT, "compressed_custom_mm: row_stride_tiles_0 exceeds the 18-bit range of an Input0 tile index");

    std::uint32_t row_start_l1_tile_idx_0 = start_l1_tile_idx_0;
    for (std::uint32_t r = 0; r < rt_dim; r++)
    {
        execute_row(row_start_l1_tile_idx_0);
        row_start_l1_tile_idx_0 += row_stride_tiles_0;
    }
}

/**
 * @brief Unpacks operands for compressed matrix multiply for rt_dim Input0 tile-rows: Input0 [rt_dim, kt_dim] ->
 *        SrcB, and Input1 [kt_dim, ct_dim] -> SrcA once per tile-row.
 *
 * Runs the execute for one tile-row once per row, so every row is a pass over the weight tiles of the call and
 * their metadata.
 *
 * @param base_address_in1: L1 address of the compressed weight stream, in 16 B units (L1_ADDRESS()).
 * @param base_address_meta: Word-aligned byte address of the metadata, one word per weight tile. Not L1_ADDRESS():
 *        the RISC-V reads it.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1.
 * @param start_l1_tile_idx_0: Start software-tile index of the first tile-row in the Input 0/SrcB L1 buffer. The
 *        start of every tile-row, start_l1_tile_idx_0 + r * row_stride_tiles_0, has the bound that the execute for
 *        one tile-row gives for its start index.
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32]: the one the init was called with.
 * @param rt_dim: Number of Input 0 tile-rows, values >= 1. The rt_dim * ct_dim output tiles must fit one Dest section.
 * @param row_stride_tiles_0: Distance from one tile-row to the next in the Input 0/SrcB L1 buffer, in software tiles:
 *        row r starts at tile start_l1_tile_idx_0 + r * row_stride_tiles_0. For an Input 0 stored in row-major (r, k)
 *        order it is the number of tiles of a row, which is more than kt_dim when the caller splits K over calls.
 *        Values below 2^18.
 * @note Call @ref _llk_unpack_compressed_custom_mm_init_ before this function. Until
 *       @ref _llk_unpack_compressed_custom_mm_uninit_ only the executes of this op may issue unpack instructions.
 * @note On the math thread, pair with the @ref _llk_math_compressed_custom_mm_ that takes rt_dim, with the same
 *       rt_dim, kt_dim and ct_dim. With rt_dim = 1 this function does what the execute for one tile-row does, so
 *       the math execute for one tile-row pairs with it as well.
 */
inline void _llk_unpack_compressed_custom_mm_(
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
    { _llk_unpack_compressed_custom_mm_(base_address_in1, base_address_meta, kt_dim, ct_dim, row_start_l1_tile_idx_0 /*start_l1_tile_idx_0*/, src_b_shape); };
    _llk_unpack_compressed_custom_mm_rt_dim_loop_(start_l1_tile_idx_0, rt_dim, row_stride_tiles_0, execute_row);
}

/**
 * @brief Turns the UNPACR0 ARG FIFO back off, so that later ops unpack from their buffer descriptors again.
 *
 * Without this call a later op hangs as soon as it issues an UNPACR0 or UNPACR_DEST instruction without an index
 * increment (TILE, FACE, ROW): with the ARG FIFO on, such an instruction waits for an entry that nobody pushes.
 *
 * @note Call after the last @ref _llk_unpack_compressed_custom_mm_, then call the next unpack op's init.
 */
inline void _llk_unpack_compressed_custom_mm_uninit_()
{
    // The RISC-V does not wait for the unpacker to take the last entries: the disable is behind their UNPACR0_TILEs in
    // the instruction stream.
    _llk_unpack_compressed_custom_mm_arg_fifo_cfg_<false /*ENABLE*/>();
}
