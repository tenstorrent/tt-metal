// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The Dest tile chain (Quasar, experimental): Dest handed from thread to thread a tile at a time
// (llk_dest_tile_chain.h and its three sides: llk_math_dest_tiles.h, llk_pack_dest_tiles.h, llk_sfpu_bcast_rows.h).
//
// The kernel runs CHAIN_PASSES passes over accumulators in Dest, as the Quasar conv2d codegen kernels do. A pass's
// accumulators are pass.tiles Dest tiles of one Dest section (a half of the 16-bit Dest), from the section's tile
// FIRST_TILE on; the two sections take turns. Into each of them the math thread sums KT_DIM products of an input 0
// tile (row-major in L1, tilized into SrcB) and an input 1 tile. It hands the pass's first pass.own tiles to the pack
// thread with a unit each, behind the product after a tile's last one, and the others, at least two, with one unit
// behind the pass's last product. The pack thread packs a tile once it is handed over and hands it on to the fourth
// thread; where pass.done says so it hands the pass's last tile on itself, by a pack of one row into the scratch row.
// From the second pass on the fourth thread copies a row of buffer C down every tile of the pass's section, each once
// the packer has read what the section's pass before left in it, and the math thread takes the section when all its
// tiles have their rows. The first pass starts without the chain: its section is free, and cleared since the launch.
//
// An output tile is therefore its start row in each of its rows (zero in the first pass) plus its products. Buffer C
// holds the start rows and, behind them, the report tile: the scratch row, and the units that the fourth thread reads
// back from the chain's three semaphores once every thread has run its last instruction of the chain.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"

namespace
{
// A Dest section of the chain: a half of the 16-bit Dest, in 32x32 tiles.
constexpr std::uint32_t tile_dest_rows = ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM;
constexpr std::uint32_t section_tiles  = ckernel::trisc::DEST_REGISTER_HALF_SIZE / tile_dest_rows;
// A row of buffer C, which is read and written a row of 16 Float16_b datums at a time.
constexpr std::uint32_t row_bytes = ckernel::trisc::FACE_C_DIM * sizeof(std::uint16_t);

// One pass, as test_dest_tile_chain_quasar.py packs it into a word (PASS_FIELDS: the fields from bit 0 up).
struct ChainPass
{
    std::uint32_t tiles; // its accumulators
    std::uint32_t own;   // the first `own` of them have a unit each, the others (two at least) share one
    bool done;           // the pack thread hands the pass's last tile on itself
    std::uint32_t lead;  // the row of the load that the pass's first tile starts from
    std::uint32_t half;  // L1 rows from a loaded row's left half to its right half; 0: the rows of the load before
    std::uint32_t row0;  // L1 row of the left half of the load's row 0
    std::uint32_t row1;  // the same for its row 1
};

// Takes the low `bits` bits off a word.
inline std::uint32_t take_bits(std::uint32_t& word, const std::uint32_t bits)
{
    const std::uint32_t field = word & ((1u << bits) - 1);
    word >>= bits;
    return field;
}

inline ChainPass chain_pass(std::uint32_t word)
{
    ChainPass pass;
    pass.tiles = take_bits(word, 4 /*bits*/);
    pass.own   = take_bits(word, 3 /*bits*/);
    pass.done  = take_bits(word, 1 /*bits*/) != 0;
    pass.lead  = take_bits(word, 1 /*bits*/);
    pass.half  = take_bits(word, 5 /*bits*/);
    pass.row0  = take_bits(word, 9 /*bits*/);
    pass.row1  = take_bits(word, 9 /*bits*/);
    return pass;
}

// The Dest tile of a pass's first accumulator.
inline std::uint32_t first_dest_tile(const std::uint32_t pass, const std::uint32_t first_tile)
{
    return (pass % 2) * section_tiles + first_tile;
}
} // namespace

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CHAIN_PASSES      = params.CHAIN_PASSES;
    const std::uint32_t KT_DIM            = params.KT_DIM;
    const std::uint32_t IN0_POOL          = params.IN0_POOL;
    const std::uint32_t IN1_POOL          = params.IN1_POOL;
    const std::uint32_t* const PASS_SHAPE = params.PASS_SHAPE;
    const Operand& buffer_A               = params.buffer_A;
    const Operand& buffer_B               = params.buffer_B;
#endif

    set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);

    // Matmul flips the unpacker roles: input 0 goes through UNPACKER1 into SrcB, input 1 through UNPACKER0 into SrcA.
    // Input 0's tiles lie row-major one under the other, so a tile's rows are one tile row (two faces) apart.
    const ckernel::TensorShape shape = ckernel::DEFAULT_TENSOR_SHAPE;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_in0 = ckernel::trisc::BFD_ID_UNP1;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
    constexpr std::uint8_t bfd_in1 = ckernel::trisc::BFD_ID_UNP0;
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));
    _llk_unpack_matmul_tilize_in0_init_(shape, shape, shape.num_faces_c_dim /*row_pitch_faces*/);

    // Product n takes tile n % IN0_POOL of input 0 and tile n % IN1_POOL of its K step's input 1 tiles; every product
    // releases both source registers.
    std::uint32_t product = 0;
    for (std::uint32_t p = 0; p < CHAIN_PASSES; ++p)
    {
        const ChainPass pass = chain_pass(PASS_SHAPE[p]);
        for (std::uint32_t k = 0; k < KT_DIM; ++k)
        {
            for (std::uint32_t q = 0; q < pass.tiles; ++q, ++product)
            {
                _llk_unpack_matmul_tilize_in0_load_in1_(bfd_in1, k * IN1_POOL + product % IN1_POOL);
                _llk_unpack_matmul_tilize_in0_load_in0_(shape, bfd_in0, (product % IN0_POOL) * ckernel::trisc::TILE_R_DIM);
            }
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_dest_tile_chain.h"
#include "experimental/llk_math_dest_tiles.h"
#include "experimental/llk_math_matmul_reuse.h"
#include "llk_math_common.h"
#include "llk_sync.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CHAIN_PASSES      = params.CHAIN_PASSES;
    const std::uint32_t KT_DIM            = params.KT_DIM;
    const std::uint32_t FIRST_TILE        = params.FIRST_TILE;
    const std::uint32_t* const PASS_SHAPE = params.PASS_SHAPE;
#endif
    static_assert(!is_fp32_dest_acc_en, "the tile chain's sections are the halves of a 16-bit Dest");

    // The thread as an operation that hands Dest over a section at a time can leave it, on the second half of Dest:
    // the chain's init has to bring it back to the first.
    ckernel::trisc::_update_dest_register_offset_<is_fp32_dest_acc_en>();
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());

    _llk_math_dest_tiles_init_();

    const DataFormat src_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
    _llk_math_matmul_reuse_init_<MATH_FIDELITY>(src_format, src_format);

    for (std::uint32_t p = 0; p < CHAIN_PASSES; ++p)
    {
        const ChainPass pass         = chain_pass(PASS_SHAPE[p]);
        const std::uint32_t dest_row = first_dest_tile(p, FIRST_TILE) * tile_dest_rows;
        _llk_math_matmul_reuse_block_at_(dest_row);
        if (p != 0)
        {
            // What the pass before owes, its tiles without a unit of their own, AHEAD of the wait for this pass's
            // section. (The first pass's section is free.)
            _llk_math_dest_tiles_post_();
            _llk_math_dest_tiles_start_();
        }
        for (std::uint32_t k = 0; k < KT_DIM; ++k)
        {
            for (std::uint32_t q = 0; q < pass.tiles; ++q)
            {
                // (no product closes a block: the Dest address goes back to the pass's first tile by block_at)
                _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(src_format, src_format, ckernel::p_setrwc::CLR_AB, false /*block_done*/);
                // The unit of the tile before, where it has its own: behind the product after its last one.
                if (k + 1 == KT_DIM && q != 0 && q <= pass.own)
                {
                    _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::ACC_DONE>();
                }
            }
            if (k + 1 != KT_DIM)
            {
                _llk_math_matmul_reuse_block_at_(dest_row);
            }
        }
    }
    // What the last pass owes.
    _llk_math_dest_tiles_post_();
    // The thread's last instruction: a unit that the fourth thread takes ahead of its report.
    _llk_sync_post_(ckernel::trisc::semaphore::MATH_SFPU);
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_pack_dest_tiles.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_sync.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CHAIN_PASSES      = params.CHAIN_PASSES;
    const std::uint32_t FIRST_TILE        = params.FIRST_TILE;
    const std::uint32_t ROW_TILES         = params.ROW_TILES;
    const std::uint32_t SCRATCH_ROW       = params.SCRATCH_ROW;
    const std::uint32_t* const PASS_SHAPE = params.PASS_SHAPE;
    const Operand& buffer_Res             = params.buffer_Res;
    const Operand& buffer_C               = params.buffer_C;
#endif

    // The packer as an operation that hands Dest over a section at a time can leave it, reading the second half of
    // Dest: the chain's init has to bring it back to the register's start.
    ckernel::trisc::_update_dest_register_offset_<is_fp32_dest_acc_en>();
    ckernel::trisc::_set_packer_dest_registers_<ckernel::p_pacr::PACK0, ckernel::DstSync::SyncHalf>();

    _llk_pack_hw_configure_<ckernel::p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE);
    // The scratch row lies in the report tile, behind buffer C's row tiles.
    _llk_pack_dest_tiles_init_<ckernel::p_pacr::PACK0>(static_cast<DataFormat>(formats.pack_dst), L1_ADDRESS(buffer_C[ROW_TILES] + SCRATCH_ROW * row_bytes));

    std::uint32_t pass_l1_tile = 0; // the pass's first tile in the output buffer
    bool free_previous         = false;
    for (std::uint32_t p = 0; p < CHAIN_PASSES; ++p)
    {
        const ChainPass pass      = chain_pass(PASS_SHAPE[p]);
        const std::uint32_t first = first_dest_tile(p, FIRST_TILE);
        for (std::uint32_t q = 0; q < pass.tiles; ++q)
        {
            // A unit for each tile that has its own and for the first of the tiles behind them, which share one. A
            // pass's tiles go to L1 in the reverse of their Dest order.
            const bool take = q <= pass.own;
            _llk_pack_dest_tile_(first + q, pass_l1_tile + pass.tiles - 1 - q, ckernel::DEFAULT_TENSOR_SHAPE, free_previous, take);
            free_previous = true;
        }
        if (pass.done)
        {
            _llk_pack_dest_tiles_done_();
            free_previous = false;
        }
        pass_l1_tile += pass.tiles;
    }
    // The thread's last instruction: a unit that the fourth thread takes ahead of its report.
    _llk_sync_post_(ckernel::trisc::semaphore::PACK_SFPU);
}

#endif

#ifdef LLK_TRISC_ISOLATE_SFPU

#include "experimental/llk_dest_tile_chain.h"
#include "experimental/llk_sfpu_bcast_rows.h"
#include "llk_sync.h"
#include "params.h"

namespace
{
// A semaphore's units as a Float16_b datum of the report: 1 + units / 128 (units in the mantissa of 1.0).
inline std::uint16_t units_datum(const std::uint32_t units)
{
    constexpr std::uint16_t float16_b_one = 0x3F80;
    constexpr std::uint32_t mantissa_mask = 0x7F;
    return static_cast<std::uint16_t>(float16_b_one | (units & mantissa_mask));
}

// The units a chain semaphore holds behind a unit posted into it and the chain's init: none.
template <std::uint8_t SEMAPHORE>
inline std::uint32_t units_behind_init()
{
    _llk_dest_tile_chain_post_<SEMAPHORE>();
    _llk_dest_tile_chain_init_<SEMAPHORE>();
    ckernel::tensix_sync();
    return ckernel::semaphore_read(SEMAPHORE);
}
} // namespace

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CHAIN_PASSES      = params.CHAIN_PASSES;
    const std::uint32_t FIRST_TILE        = params.FIRST_TILE;
    const std::uint32_t ROW_TILES         = params.ROW_TILES;
    const std::uint32_t REPORT_ROW        = params.REPORT_ROW;
    const std::uint32_t* const PASS_SHAPE = params.PASS_SHAPE;
    const Operand& buffer_C               = params.buffer_C;
#endif

    // The thread as an SFPU operation on Dest can leave it, on the second half of Dest: the row broadcast names its
    // tiles in the whole register, so its init has to bring the thread's Dest section base back to the start.
    ckernel::trisc::_update_dest_register_offset_<is_fp32_dest_acc_en>();
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());

    _llk_sfpu_bcast_rows_init_(static_cast<DataFormat>(formats.unpack_A_src), L1_ADDRESS(buffer_C[0]));

    // The tiles of each section's last pass: what the pack thread hands on of it, a unit a tile.
    std::uint32_t packed[2] = {0, 0};
    for (std::uint32_t p = 0; p < CHAIN_PASSES; ++p)
    {
        const ChainPass pass        = chain_pass(PASS_SHAPE[p]);
        const std::uint32_t section = p % 2;
        // (the first pass starts without the chain)
        if (p != 0)
        {
            if (pass.half != 0)
            {
                _llk_sfpu_bcast_rows_load_(pass.row0, pass.row0 + pass.half, pass.row1, pass.row1 + pass.half);
            }
            _llk_sfpu_bcast_rows_start_(first_dest_tile(p, FIRST_TILE));
            for (std::uint32_t q = 0; q < pass.tiles; ++q)
            {
                // The tiles take the load's rows lead, other, other, lead, ...; a tile that the section's pass before
                // had is written once the packer has read it.
                const std::uint32_t row = (q ^ (q >> 1) ^ pass.lead) & 1;
                _llk_sfpu_bcast_rows_tile_(row, q < packed[section] /*take_free*/);
            }
            _llk_sfpu_bcast_rows_done_();
            // The units of the tiles that the section's pass before had beyond this pass's.
            for (std::uint32_t q = pass.tiles; q < packed[section]; ++q)
            {
                _llk_sfpu_bcast_rows_skip_tile_();
            }
        }
        packed[section] = pass.tiles;
    }
    // The units of the last passes' tiles, which no start value follows.
    for (std::uint32_t q = 0; q < packed[0] + packed[1]; ++q)
    {
        _llk_sfpu_bcast_rows_skip_tile_();
    }

    // The report. The math and the pack thread end with a unit each for this thread, on the two semaphores of a Dest
    // loan to it, which the chain leaves alone. Once it has taken both and run its own instructions, every instruction
    // of the chain has run on every thread, and the chain's semaphores hold what it left in them.
    volatile std::uint16_t* const report = reinterpret_cast<volatile std::uint16_t*>(buffer_C[ROW_TILES] + REPORT_ROW * row_bytes);
    _llk_sync_get_(ckernel::trisc::semaphore::MATH_SFPU);
    _llk_sync_get_(ckernel::trisc::semaphore::PACK_SFPU);
    ckernel::tensix_sync();
    const std::uint32_t acc_done_left  = ckernel::semaphore_read(ckernel::dest_tile_chain::ACC_DONE);
    const std::uint32_t tile_free_left = ckernel::semaphore_read(ckernel::dest_tile_chain::TILE_FREE);
    std::uint32_t half_ready_left      = ckernel::semaphore_read(ckernel::dest_tile_chain::HALF_READY);
    report[0]                          = units_datum(acc_done_left);
    report[1]                          = units_datum(tile_free_left);
    report[2]                          = units_datum(half_ready_left);
    // Then a unit of the thread's own semaphore, which must read back as one, and its take. (Only from zero: a post
    // at the semaphore's maximum would wait for a take that does not come.)
    if (half_ready_left == 0)
    {
        _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::HALF_READY>();
        ckernel::tensix_sync();
        report[3] = units_datum(ckernel::semaphore_read(ckernel::dest_tile_chain::HALF_READY));
        _llk_dest_tile_chain_get_<ckernel::dest_tile_chain::HALF_READY>();
        ckernel::tensix_sync();
        half_ready_left = ckernel::semaphore_read(ckernel::dest_tile_chain::HALF_READY);
        report[4]       = units_datum(half_ready_left);
    }
    // Last the chain's init on its own, again only from zero. The threads' inits find their semaphores at zero, where
    // the operation before left them, so only here does a semaphore hold a unit when its init comes.
    if (acc_done_left == 0)
    {
        report[5] = units_datum(units_behind_init<ckernel::dest_tile_chain::ACC_DONE>());
    }
    if (tile_free_left == 0)
    {
        report[6] = units_datum(units_behind_init<ckernel::dest_tile_chain::TILE_FREE>());
    }
    if (half_ready_left == 0)
    {
        report[7] = units_datum(units_behind_init<ckernel::dest_tile_chain::HALF_READY>());
    }
}

#endif
