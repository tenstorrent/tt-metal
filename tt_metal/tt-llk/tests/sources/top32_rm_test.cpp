// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Top32 row-major sort (the DeepSeek top32_rm family) -- Blackhole only.
//
// Unblocked by tt-metal #52713 merging, which is what put these headers on main:
//   llk_lib/experimental/llk_unpack_A_top32_rm.h      _llk_unpack_A_top32_rm_init_ / _
//   llk_lib/experimental/llk_math_top32_rm.h          _llk_math_top32_rm_init_ / _
//   sfpu/experimental/ckernel_sfpu_deepseek_top32_rm.h
//       _top32_rm_init_,
//       _bitonic_top32_phases_steps_, _bitonic_top32_merge_, _bitonic_top32_rebuild_
// Before this file every one of them was uncalled from tests/sources -- the only occurrence
// of _top32_rm_init_ in the test tree was inside a comment in sort_headers_coexist_test.cpp.
//
// What the op does
// ----------------
// One row of `TOP32_ROW_ELEMENTS` values plus a parallel row of indices, in ROW-MAJOR L1
// (element i at byte i * datum_size -- not tilized), reduced to the 32 largest values in
// descending order together with the index each came from.
//
// The unpack is the whole reason this family has its own LLK. `_llk_unpack_A_top32_rm_`
// takes 64 consecutive row-major elements and lands them in the FIRST COLUMN of 64 Dest
// rows: 16 elements per face at a 16-row stride, transposed within the face. So one Dest
// tile holds a 64-element working set as a column, which is the layout the bitonic sort
// addresses (its distances are 8/16/32/64 Dest ROWS). Values live in Dest tile
// VALUE_TILE, indices at VALUE_TILE + 2 -- a fixed +128 Dest rows, which is where
// bitonic_top32_load16/store16 expect them (`dst_indices_offset = 128`).
//
// Sequence, mirroring tests/tt_metal/tt_metal/test_kernels/compute/top32_rm_dev_compute.cpp
// (the only in-tree consumer) statement for statement:
//
//   chunk 0            unpack 64 values + 64 indices -> tiles 0 / 2
//                      phases_steps(descending)   full bitonic sort of the 64-slot column
//                      merge(across_tiles=false)  keep the max half
//                      rebuild(descending)        make the survivors monotone again
//   each later chunk   unpack 64 (or 32) more     -> tiles 1 / 3
//                      phases_steps(descending), merge(false), rebuild(ASCENDING)
//                      merge(across_tiles=true)   tile 1's top32 against tile 0's
//                      rebuild(descending)        on tile 0, the running top32
//
// The last chunk of a row that is 32 (mod 64) is unpacked with num_faces=2. That is not a
// padding shortcut: `_llk_unpack_A_top32_rm_` clears SrcA to -infinity before unpacking
// (TTI_UNPACR_NOP ... CLR_SRC_NEGINF), so the two unfed faces are -inf and lose every
// comparison, while `_llk_math_top32_rm_` still moves all four faces.
//
// Formats, and why one format for both operands
// ---------------------------------------------
// The consumer runs bf16 values and uint32 indices, which needs a srcA format reconfig
// between the two unpacks (`reconfig_data_format_srca`) and a pack reconfig on the way
// out. This driver instead carries indices as bf16 floats holding the integer itself,
// which is exact for index < 256 (8 mantissa bits) and therefore for every row length
// this test sweeps -- the same trick test_topk.py uses, minus the bit reinterpretation.
// One format for both operands means no reconfig on either side, so what is measured is
// the sort, not the reconfig sequence. The reconfig path is C3's territory
// (experimental_reconfig_escape_test.cpp) and the uint32-index path needs Mode B's
// transpose route to be worth it -- both recorded as follow-ups.
//
// dest_acc is a real axis here rather than a formality: it picks the index word width in
// the sort (`InstrModLoadStore::INT32` vs `UINT16` in bitonic_top32_load16/store16) AND the
// Dest-move opcode in `llk_math_top32_rm_configure_mop` (ELWADD against a zeroed SrcB at
// fp32 Dest, MOVA2D otherwise). The consumer only ever builds fp32 Dest, so the
// dest_acc=No cells are the first exercise the 16-bit half of this family has had.
//
// TOP32_MODE = 1: the pre-sorted 1024 path
// ----------------------------------------
// The second mode covers the other three SFPU entry points --
// _bitonic_top32_of_1024_rm_pre_sorted_{prep,combine,final}_ -- and mirrors
// top32_rm_dev_compute_v2.cpp, which is what the consumer runs at >= 1024 elements. It
// does NOT use this family's unpack: a whole 32x32 tile is transposed into Dest
// (transpose_tile's LLK sequence), so each Dest column holds 32 of the row's elements, and
// prep/combine/final reduce 16 columns at a time instead of one 64-slot column.
//
// The contract that mode carries, and the reason it needs its own stimuli: the input must
// already be sorted into descending runs of 32 ("pre_sorted" in the function names). prep
// only builds bitonic sequences out of runs that are already monotone; hand it unsorted
// data and it returns a wrong answer rather than failing. This driver leaves that to the
// python side, which generates the same shape the family's own dev test does (value keyed
// on i % 32, descending, plus a per-group tiebreak).
//
// Mode 1 is Float32-only, and that is forced rather than chosen: at >= 1024 elements the
// indices leave bf16's exactly-representable range, and so do value tiebreaks fine enough
// to keep 32 group leaders distinct. Float32 also routes the transpose through its 32-bit
// path (unpack-to-dest + _llk_math_transpose_dest_), which is the branch transpose_tile
// takes for uint32 index tiles in the consumer.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals required by the test framework.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static constexpr ckernel::DstSync DST_SYNC = ckernel::DstSync::SyncHalf;

// Dest layout. The sort reads its index operand at a fixed +2 tiles from the value tile,
// so these four are not free choices.
static constexpr std::uint32_t VALUE_TILE       = 0; // running top32 values
static constexpr std::uint32_t INDEX_TILE       = 2; // running top32 indices  (VALUE_TILE + 2)
static constexpr std::uint32_t STAGE_VALUE_TILE = 1; // incoming chunk's values
static constexpr std::uint32_t STAGE_INDEX_TILE = 3; // incoming chunk's indices

// Elements one _llk_unpack_A_top32_rm_ call moves: FACE_R_DIM per face, 4 faces.
static constexpr std::uint32_t ELEMENTS_PER_CHUNK = 4 * 16;

// Faces the chunk starting at `first` feeds: 4 for a full 64, 2 for a trailing 32.
inline std::uint32_t chunk_num_faces(std::uint32_t first, std::uint32_t row_elements)
{
    return (first + ELEMENTS_PER_CHUNK > row_elements) ? 2 : 4;
}

// Mode 1 walks whole tiles first, then finishes any remainder in 64-element chunks.
static constexpr std::uint32_t ELEMENTS_PER_TILE = 32 * 32;

static constexpr bool PRE_SORTED_MODE = (TOP32_MODE == 1);
// Held mode programs ADDR_MOD_6 once per row, so every SFPU step runs with own_addrmod = false.
static constexpr bool OWN_ADDRMOD = !TOP32_HELD_ADDRMOD;

// Through the Metal wrappers the unpack branch is the wrapper's choice (Int32 src to Dest, the
// rest through SrcA) while the math thread branches on unpack_to_dest. For the non-Int32 formats
// this sweep uses they agree only when it is false, so make the other case a build error rather
// than a hang; the wrapper's Int32 (Dest) branch is therefore out of this driver's reach.
static_assert(
    !(TOP32_VIA_WRAPPERS && !PRE_SORTED_MODE && unpack_to_dest),
    "via_wrappers mode 0 sends non-Int32 formats through SrcA; build it with unpack_to_dest=false");

#ifdef LLK_TRISC_UNPACK

// The experimental top32_rm LLK headers carry unused parameters that predate this test:
// nothing outside the Metal JIT build compiled them, and that build does not treat
// -Wunused-* as errors. The tt-llk harness does (-Wall -Werror -Wunused-parameter), so the
// two diagnostics are suppressed across this include alone -- neither editing the kernel nor
// relaxing the flag for every test.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_unpack_A_top32_rm.h"
#pragma GCC diagnostic pop
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

#if TOP32_VIA_WRAPPERS
// The Metal unpack wrapper (experimental/llk_unpack_A_top32_rm_api.h) picks the branch from the
// src format (Float32 goes through SrcA, narrowed to Float16_b at dest_acc=No or Tf32 at
// dest_acc=Yes) and computes each chunk's L1 offset from the operand's formats, read through the
// per-kernel Metal tables. The harness has no CBs, so the tables are defined here: operand 0 is
// the values row, operand 1 the indices.
#include "internal/circular_buffer_interface.h"

CBInterface cb_interface[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_src_format[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_dst_format[NUM_CIRCULAR_BUFFERS];
// Read by llk_operands.h accessors the top32 wrapper does not call; defined so the header compiles.
std::uint8_t unpack_tile_num_faces[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_partial_face[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_tile_face_r_dim[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_narrow_tile[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_tile_r_dim[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_tile_c_dim[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_num_faces_r_dim[NUM_CIRCULAR_BUFFERS];
std::uint8_t unpack_num_faces_c_dim[NUM_CIRCULAR_BUFFERS];

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_unpack_A_top32_rm_api.h"
#pragma GCC diagnostic pop

static constexpr std::uint32_t VALUES_OPERAND  = 0;
static constexpr std::uint32_t INDICES_OPERAND = 1;

inline void bind_operand(std::uint32_t operand, std::uint32_t buffer_address, std::uint32_t src_format, std::uint32_t dst_format)
{
    // The wrapper takes the unpack-to-dest branch exactly for an Int32 src; the math thread was built
    // for unpack_to_dest. They have to be the same answer, or unpack and math wait on different events.
    LLK_ASSERT(
        ((src_format & 0xf) == to_underlying(DataFormat::Int32)) == unpack_to_dest,
        "src format picks a different unpack branch than the math thread was built for");
    unpack_src_format[operand] = src_format;
    unpack_dst_format[operand] = dst_format;
    // Metal keeps CB pointers in 16-byte words; the wrapper applies the same -1 that L1_ADDRESS does.
    get_local_cb_interface(operand).fifo_rd_ptr = buffer_address >> CIRCULAR_BUFFER_COMPUTE_ADDR_SHIFT;
}

// One operand of one chunk through the Metal wrapper: branch, L1 offset and dummy valid are its.
inline void unpack_chunk(std::uint32_t operand, std::uint32_t chunk, std::uint32_t num_faces)
{
    llk_unpack_A_top32_rm_init(operand);
    llk_unpack_A_top32_rm(operand, chunk, num_faces);
}
#endif

// One operand of one chunk. Re-initialising per call mirrors the consumer, which has to
// because it reconfigures srcA between the value and index operands.
//
// Two branches. The wrapper keys on the src format being Int32 and sends Float32 through SrcA;
// here unpack_to_dest = is_32bit sends Float32 to Dest as well, so the two agree only for Int32:
//
//   16-bit  the unpacker does the within-face 16x16 transpose itself and clears SrcA to
//           -infinity first, so unfed faces lose every comparison.
//   32-bit  the datum is too wide for SrcA, so the tile goes straight to Dest and the
//           within-face transpose moves to the math thread. Nothing clears to -infinity:
//           unfed faces arrive as ZEROACC zeros, so a partially-filled chunk is only safe
//           for strictly positive inputs.
inline void unpack_chunk(
    std::uint32_t base_address, std::uint32_t chunk, std::uint32_t num_faces, std::uint32_t datum_bytes, std::uint32_t src_format, std::uint32_t dst_format)
{
    // L1 addresses are 16-byte words; one chunk is 64 row-major datums.
    const std::uint32_t chunk_addr_stride = (ELEMENTS_PER_CHUNK * datum_bytes) / 16;
    _llk_unpack_A_top32_rm_init_<unpack_to_dest>(unpack_to_dest ? 0 : 1 /* within_face_16x16_transpose */, src_format, dst_format);
    _llk_unpack_A_top32_rm_<unpack_to_dest>(num_faces, base_address + chunk * chunk_addr_stride, src_format, dst_format);
    if constexpr (unpack_to_dest)
    {
        _llk_unpack_set_srcb_dummy_valid_();
    }
}

// Mode 1: transpose_tile's unpack half. The 32-bit branch leaves the within-face 16x16
// transpose to the math thread's _llk_math_transpose_dest_ and needs the SrcB dummy valid
// that transpose feeds on; the branch is picked by the format, exactly as
// api/compute/transpose.h picks it.
inline void unpack_transpose_tile(std::uint32_t l1_tile, std::uint32_t src_format, std::uint32_t dst_format)
{
#ifdef ARCH_BLACKHOLE
    // the RISC-acknowledged handshake, as the isolate mocks, the chunk path and the math thread speak (u2d_math_risc_ack in the math thread)
    _llk_unpack_A_<
        BroadcastType::NONE,
        false /* acc_to_dest */,
        EltwiseBinaryReuseDestType::NONE,
        unpack_to_dest,
        false /* z_stride_per_tile */,
        true /* math_risc_ack */>(L1_ADDRESS(l1_tile), src_format, dst_format);
#else
    _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(L1_ADDRESS(l1_tile), src_format, dst_format);
#endif
    if constexpr (unpack_to_dest)
    {
        _llk_unpack_set_srcb_dummy_valid_();
    }
}

inline void top32_perf_unpack_mock()
{
    if constexpr (unpack_to_dest)
    {
        // Stand in only for unpack's half of the unpack-to-Dest protocol. Math still
        // executes the same transpose/copy helpers measured by L1_TO_L1.
        _perf_unpack_to_dest_handshakes<true /* math_risc_ack */>();
        _llk_unpack_set_srcb_dummy_valid_();
    }
    else
    {
        _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(1);
    }
}

inline void top32_perf_unpack_chunk_mock()
{
    if constexpr (unpack_to_dest)
    {
        top32_perf_unpack_mock();
    }
    else
    {
        _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
    const std::uint32_t top32_row_elements = params.TOP32_ROW_ELEMENTS;
    const std::uint32_t top32_datum_bytes  = params.TOP32_DATUM_BYTES;
#else
    constexpr std::uint32_t top32_row_elements = TOP32_ROW_ELEMENTS;
    constexpr std::uint32_t top32_datum_bytes  = TOP32_DATUM_BYTES;
#endif
    const std::uint32_t src_format = formats.unpack_A_src;
    const std::uint32_t dst_format = formats.unpack_A_dst;
    const std::uint32_t num_tile_chunks = top32_row_elements / ELEMENTS_PER_TILE;
    const std::uint32_t tail_first      = num_tile_chunks * ELEMENTS_PER_TILE;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, TILE_NUM_FACES, TILE_NUM_FACES);
        PROFILER_SYNC();
    }

    const std::uint32_t values_base  = L1_ADDRESS(buffer_A[0]);
    const std::uint32_t indices_base = L1_ADDRESS(buffer_B[0]);

#if TOP32_VIA_WRAPPERS
    if constexpr (!PRE_SORTED_MODE)
    {
        bind_operand(VALUES_OPERAND, buffer_A[0], src_format, dst_format);
        bind_operand(INDICES_OPERAND, buffer_B[0], src_format, dst_format);
    }
#endif

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PRE_SORTED_MODE)
                {
                    for (std::uint32_t chunk = 0; chunk < num_tile_chunks; ++chunk)
                    {
                        top32_perf_unpack_mock();
                        top32_perf_unpack_mock();
                    }
                }
                const std::uint32_t first_chunk = PRE_SORTED_MODE ? tail_first : 0;
                for (std::uint32_t first = first_chunk; first < top32_row_elements; first += ELEMENTS_PER_CHUNK)
                {
                    top32_perf_unpack_chunk_mock();
                    top32_perf_unpack_chunk_mock();
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PRE_SORTED_MODE)
                {
                    for (std::uint32_t chunk = 0; chunk < num_tile_chunks; chunk++)
                    {
                        // transpose_init, per api/compute/transpose.h: transpose_of_faces always, acc_to_dest
                        // false, within-face 16x16 only on the non-32-bit path where the unpacker does the whole
                        // 32x32 by itself. Re-run per chunk to stay in step with the math thread's own re-init.
                        _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                            1 /* transpose_of_faces */,
                            unpack_to_dest ? 0 : 1 /* within_face_16x16_transpose */,
                            ckernel::DEFAULT_TENSOR_SHAPE,
                            src_format,
                            dst_format);

                        unpack_transpose_tile(buffer_A[chunk], src_format, dst_format);
                        unpack_transpose_tile(buffer_B[chunk], src_format, dst_format);
                    }
                }

                // Mode 0 walks the whole row; mode 1 only the remainder after its whole tiles,
                // which is how top32_rm_dev_compute_v2.cpp finishes a non-tile-aligned row.
                const std::uint32_t first_chunk = PRE_SORTED_MODE ? tail_first : 0;
                for (std::uint32_t first = first_chunk; first < top32_row_elements; first += ELEMENTS_PER_CHUNK)
                {
                    const std::uint32_t chunk     = first / ELEMENTS_PER_CHUNK;
                    const std::uint32_t num_faces = chunk_num_faces(first, top32_row_elements);

#if TOP32_VIA_WRAPPERS
                    // Mode 0 drives the Metal wrapper; mode 1 keeps the primitives for its tail.
                    if constexpr (!PRE_SORTED_MODE)
                    {
                        unpack_chunk(VALUES_OPERAND, chunk, num_faces);
                        unpack_chunk(INDICES_OPERAND, chunk, num_faces);
                    }
                    else
                    {
                        unpack_chunk(values_base, chunk, num_faces, top32_datum_bytes, src_format, dst_format);
                        unpack_chunk(indices_base, chunk, num_faces, top32_datum_bytes, src_format, dst_format);
                    }
#else
                    unpack_chunk(values_base, chunk, num_faces, top32_datum_bytes, src_format, dst_format);
                    unpack_chunk(indices_base, chunk, num_faces, top32_datum_bytes, src_format, dst_format);
#endif
                }

                if constexpr (PRE_SORTED_MODE)
                {
                    // The row-major Top32 tail leaves specialized unpack geometry behind.
                    // Restore the canonical transpose configuration before the next row.
                    if constexpr (LOOP_FACTOR > 1)
                    {
                        if (loop + 1 < LOOP_FACTOR && tail_first < top32_row_elements)
                        {
                            _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
                                formats.unpack_A_src,
                                formats.unpack_B_src,
                                formats.unpack_A_dst,
                                formats.unpack_B_dst,
                                FACE_R_DIM,
                                FACE_R_DIM,
                                TILE_NUM_FACES,
                                TILE_NUM_FACES);
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#if TOP32_PRE_SORTED_MODE
// Runtime wrapper builds require Os to fit TRISC1; their perf series is measured only in SoL/O2.
#pragma GCC push_options
#if TOP32_VIA_WRAPPERS && defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
#pragma GCC optimize("Os")
#else
#pragma GCC optimize("O2")
#endif
#endif

// The experimental top32_rm LLK headers carry unused parameters that predate this test:
// nothing outside the Metal JIT build compiled them, and that build does not treat
// -Wunused-* as errors. The tt-llk harness does (-Wall -Werror -Wunused-parameter), so the
// two diagnostics are suppressed across this include alone -- neither editing the kernel nor
// relaxing the flag for every test.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_math_top32_rm.h"
#pragma GCC diagnostic pop
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpu/experimental/ckernel_sfpu_deepseek_top32_rm.h"

#if TOP32_VIA_WRAPPERS
// The Metal-side wrapper layer for this family: 7 entry points that had no caller anywhere in
// the tree. They are thin -- each is the same `_llk_math_eltwise_unary_sfpu_params_` call this
// driver makes directly -- so routing through them costs nothing and is the only way anything
// calls them. Reachable from here for the same reason deepseek_moe_gate_test.cpp can include
// llk_sfpu/ headers: the tt-llk test build has the Metal llk_api directory on its include path.
#include "experimental/llk_sfpu/llk_math_deepseek_top32_rm.h"
#endif

using namespace ckernel;

#if defined(ARCH_BLACKHOLE)
// The RISC-acknowledged unpack to dest handshake for the transpose copy: the math RISC takes its MATH_DONE post back itself, as in the drain below
template <>
struct u2d_math_risc_ack<is_fp32_dest_acc_en>
{
    static constexpr bool value = true;
};
#endif

// The consumer's sort directions, named rather than passed as 0/1 like the kernel does.
static constexpr bool DESCENDING = false;
static constexpr bool ASCENDING  = true;

// Every sort step is one SFPU call on a Dest tile under VectorMode::RC_custom -- the mode
// the consumer uses, and the one this family needs: it does its own Dest addressing (see
// set_dst_write_addr_offset_test.cpp), so the standard per-face walk must not be applied.
// Spelled through _llk_math_eltwise_unary_sfpu_params_ rather than the Metal
// SFPU_UNARY_CALL macro, which is what the other tt-llk sort driver (topk_xl_test.cpp)
// does; the expansion is the same call.
inline void top32_phases_steps(std::uint32_t dst_tile, bool direction)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_rm_local_sort<false /* APPROXIMATE */, is_fp32_dest_acc_en, OWN_ADDRMOD>(dst_tile, static_cast<int>(direction));
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_phases_steps_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, OWN_ADDRMOD>,
        dst_tile,
        VectorMode::RC_custom,
        static_cast<int>(direction));
#endif
}

inline void top32_merge(std::uint32_t dst_tile, bool across_tiles)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_rm_merge<false /* APPROXIMATE */, is_fp32_dest_acc_en, TOP32_TOP_MIN>(dst_tile, across_tiles);
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_merge_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, TOP32_TOP_MIN>,
        dst_tile,
        VectorMode::RC_custom,
        across_tiles);
#endif
}

inline void top32_rebuild(std::uint32_t dst_tile, bool direction, bool skip_second)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_rm_rebuild<false /* APPROXIMATE */, is_fp32_dest_acc_en, OWN_ADDRMOD>(dst_tile, direction, skip_second);
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_rebuild_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, OWN_ADDRMOD>,
        dst_tile,
        VectorMode::RC_custom,
        direction,
        skip_second);
#endif
}

// Mode 1's three entry points. prep's third template argument is the direction its rebuild
// leaves each column in, and the consumer alternates it per chunk -- descending for the
// first chunk, ascending for every later one -- so combine sees one bitonic sequence across
// the two tiles. It is a template argument, so both polarities are instantiated.
template <bool top_min>
inline void top32_pre_sorted_prep(std::uint32_t dst_tile)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_of_1024_rm_pre_sorted_prep<false /* APPROXIMATE */, is_fp32_dest_acc_en, top_min, OWN_ADDRMOD>(dst_tile);
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_of_1024_rm_pre_sorted_prep_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, top_min, OWN_ADDRMOD>,
        dst_tile,
        VectorMode::RC_custom,
        dst_tile);
#endif
}

inline void top32_pre_sorted_combine(std::uint32_t dst_tile)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_of_1024_rm_pre_sorted_combine<false /* APPROXIMATE */, is_fp32_dest_acc_en, OWN_ADDRMOD>(dst_tile);
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_of_1024_rm_pre_sorted_combine_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, OWN_ADDRMOD>,
        dst_tile,
        VectorMode::RC_custom,
        dst_tile);
#endif
}

inline void top32_pre_sorted_final(std::uint32_t dst_tile)
{
#if TOP32_VIA_WRAPPERS
    llk_math_deepseek_top32_of_1024_rm_pre_sorted_final<false /* APPROXIMATE */, is_fp32_dest_acc_en, OWN_ADDRMOD>(dst_tile);
#else
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_bitonic_top32_of_1024_rm_pre_sorted_final_<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en, OWN_ADDRMOD>,
        dst_tile,
        VectorMode::RC_custom,
        dst_tile);
#endif
}

// Mode 1: transpose_init's math half.
inline void math_transpose_init(std::uint32_t math_format)
{
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /* is_int_fpu_en */, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, math_format);
    if constexpr (unpack_to_dest)
    {
        _llk_math_transpose_dest_init_<false /* transpose_of_faces */, true /* is_32bit */>();
    }
}

// Mode 1: transpose_tile's math half, per format branch, mirroring api/compute/transpose.h.
// On the 32-bit path the unpacker only reordered faces, so the within-face 16x16 transpose
// happens here; on the 16-bit path the unpacker did the whole 32x32 and this is a datacopy.
inline void math_transpose_tile(std::uint32_t dst_tile, std::uint32_t math_format)
{
    _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
        dst_tile, math_format, math_format);
    if constexpr (unpack_to_dest)
    {
        _llk_math_transpose_dest_wrapper_<is_fp32_dest_acc_en, false /* transpose_of_faces */, true /* is_32bit */>(dst_tile);
    }
}

// Move one unpacked operand into its Dest tile, the math half of the pair above and split the
// same way (llk_math_top32_rm_api.h). On the 16-bit path this runs the MOP over all four faces
// always -- per the LLK's own comment, the faces the unpacker left at -infinity have to reach
// Dest too, or a trailing 32-element chunk would sort against stale data. On the 32-bit path
// the data is already in Dest and what is left is the within-face transpose.
inline void copy_chunk_to_dest(std::uint32_t dst_tile, std::uint32_t num_faces, std::uint32_t src_format, std::uint32_t dst_format)
{
    _llk_math_top32_rm_init_<is_fp32_dest_acc_en>(num_faces, dst_format);
    if constexpr (unpack_to_dest)
    {
        _llk_math_transpose_dest_init_<false /* transpose_of_faces */, true /* is_32bit */>();
        _llk_math_top32_rm_<DST_SYNC, is_fp32_dest_acc_en, true /* unpack_to_dest */>(dst_tile, src_format, dst_format, num_faces);
        _llk_math_transpose_dest_wrapper_<is_fp32_dest_acc_en, false /* transpose_of_faces */, true /* is_32bit */>(dst_tile);
    }
    else
    {
        _llk_math_top32_rm_<DST_SYNC, is_fp32_dest_acc_en, false /* unpack_to_dest */>(dst_tile, src_format, dst_format, num_faces);
    }
}

// Held mode: ADDR_MOD_6 is programmed once after the init and restored once at the end of the row.
inline void top32_hold_addrmod()
{
    if constexpr (!OWN_ADDRMOD)
    {
#if TOP32_VIA_WRAPPERS
        llk_math_deepseek_top32_rm_configure_addrmod();
#else
        ckernel::sfpu::_top32_rm_configure_addrmod_();
#endif
    }
}

inline void top32_release_addrmod()
{
    if constexpr (!OWN_ADDRMOD)
    {
#if TOP32_VIA_WRAPPERS
        llk_math_deepseek_top32_rm_restore_addrmod();
#else
        ckernel::sfpu::_top32_rm_restore_addrmod_();
#endif
    }
}

// Sort a freshly loaded 64-slot column down to its top 32, in `direction`.
// phases_steps is the full bitonic sort; merge keeps the max half; rebuild restores
// monotonicity. skip_second=true because only the surviving half is needed.
inline void sort_chunk(std::uint32_t dst_tile, bool direction)
{
    top32_phases_steps(dst_tile, direction);
    top32_merge(dst_tile, false /* across_tiles */);
    top32_rebuild(dst_tile, direction, true /* skip_second */);
}

inline void top32_perf_math_drain_direct(std::uint32_t dst_tile)
{
    math_unpack_to_dest_math_ready_risc_ack();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_tile);
    math::math_unpack_to_dest_tile_ready();
}

inline void top32_perf_math_drain(std::uint32_t loop_factor, std::uint32_t row_elements, std::uint32_t num_tile_chunks, std::uint32_t tail_first)
{
    for (std::uint32_t loop = 0; loop < loop_factor; ++loop)
    {
        if constexpr (PRE_SORTED_MODE)
        {
            for (std::uint32_t chunk = 0; chunk < num_tile_chunks; ++chunk)
            {
                const std::uint32_t value_tile = chunk == 0 ? VALUE_TILE : STAGE_VALUE_TILE;
                const std::uint32_t index_tile = chunk == 0 ? INDEX_TILE : STAGE_INDEX_TILE;
                for (const std::uint32_t tile : {value_tile, index_tile})
                {
                    if constexpr (unpack_to_dest)
                    {
                        top32_perf_math_drain_direct(tile);
                        _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
                    }
                    else
                    {
                        _perf_math_stream_clear_valid<true, false, PERF_RUN_TYPE>(1);
                    }
                }
            }
        }

        const std::uint32_t first_chunk = PRE_SORTED_MODE ? tail_first : 0;
        for (std::uint32_t first = first_chunk; first < row_elements; first += ELEMENTS_PER_CHUNK)
        {
            const bool seeds_plain_mode    = !PRE_SORTED_MODE && first == 0;
            const std::uint32_t value_tile = seeds_plain_mode ? VALUE_TILE : STAGE_VALUE_TILE;
            const std::uint32_t index_tile = seeds_plain_mode ? INDEX_TILE : STAGE_INDEX_TILE;
            for (const std::uint32_t tile : {value_tile, index_tile})
            {
                if constexpr (unpack_to_dest)
                {
                    top32_perf_math_drain_direct(tile);
                }
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
            }
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t top32_row_elements = params.TOP32_ROW_ELEMENTS;
#else
    constexpr std::uint32_t top32_row_elements = TOP32_ROW_ELEMENTS;
#endif
    const std::uint32_t math_format = formats.math;
    const std::uint32_t num_tile_chunks = top32_row_elements / ELEMENTS_PER_TILE;
    const std::uint32_t tail_first      = num_tile_chunks * ELEMENTS_PER_TILE;

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            top32_perf_math_drain(LOOP_FACTOR, top32_row_elements, num_tile_chunks, tail_first);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_<DST_SYNC>();
                }

                // _top32_rm_init_ programs this family's ADDR_MODs (each execute sets and restores ADDR_MOD_6),
                // MOP and REPLAY buffer. It cannot coexist with _topk_xl_init_<K, fused>() in one kernel -- they
                // overlap in all three (measured on BH p100a: the math thread hangs) -- which is why nothing here
                // touches the topk_xl family.
                if constexpr (PRE_SORTED_MODE)
                {
                    // Chunk 0 seeds the running top32. The transpose init is re-run before every
                    // chunk's pair of transposes, as the consumer does: the SFPU family in between owns
                    // ADDR_MOD_6 and the SFPU control register, the datacopy owns the MOP and the rest
                    // of the ADDR_MODs, and only the datacopy half has to be reinstated.
                    math_transpose_init(math_format);
                    math_transpose_tile(VALUE_TILE, math_format);
                    math_transpose_tile(INDEX_TILE, math_format);

#if TOP32_VIA_WRAPPERS
        llk_math_deepseek_top32_rm_init<false /* APPROXIMATE */>();
#else
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
        ckernel::sfpu::_top32_rm_init_();
#endif
        top32_hold_addrmod();

        top32_pre_sorted_prep<false /* top_min: descending */>(VALUE_TILE);

        for (std::uint32_t chunk = 1; chunk < num_tile_chunks; chunk++)
        {
            math_transpose_init(math_format);
            math_transpose_tile(STAGE_VALUE_TILE, math_format);
            math_transpose_tile(STAGE_INDEX_TILE, math_format);

            // Staged chunks are left ASCENDING so the two tiles form one bitonic sequence,
            // which is what combine's across_tiles merge consumes.
            top32_pre_sorted_prep<true /* top_min: ascending */>(STAGE_VALUE_TILE);
            top32_pre_sorted_combine(VALUE_TILE);
        }

        // Reduce the 16 surviving columns of F0/F1 to one: the final top32, in column 0.
        top32_pre_sorted_final(VALUE_TILE);

        // Tail, for a row that is not a multiple of 1024: fold the leftover 64-element chunks
        // into the running top32 with the plain family's Dest moves. The step sequence is v2's,
        // and it is NOT the plain mode's: where mode 0 opens with phases_steps (a full bitonic
        // sort of an arbitrary 64), v2 opens with `rebuild(skip_second=false)`, which sorts a
        // *bitonic* 64 rather than an arbitrary one. That is sound only because this mode's
        // input contract already holds -- two adjacent descending runs of 32 are bitonic as a
        // cyclic sequence -- and it is the reason the tail cannot be shared with mode 0.
        for (std::uint32_t first = tail_first; first < top32_row_elements; first += ELEMENTS_PER_CHUNK)
        {
            const std::uint32_t num_faces = chunk_num_faces(first, top32_row_elements);

            copy_chunk_to_dest(STAGE_VALUE_TILE, num_faces, math_format, math_format);
            copy_chunk_to_dest(STAGE_INDEX_TILE, num_faces, math_format, math_format);

            top32_rebuild(STAGE_VALUE_TILE, DESCENDING, false /* skip_second */);
            top32_merge(STAGE_VALUE_TILE, false /* across_tiles */);
            top32_rebuild(STAGE_VALUE_TILE, ASCENDING, true /* skip_second */);

            top32_merge(VALUE_TILE, true /* across_tiles */);
            top32_rebuild(VALUE_TILE, DESCENDING, true /* skip_second */);
        }
                }
                else
                {
#if TOP32_VIA_WRAPPERS
                    llk_math_deepseek_top32_rm_init<false /* APPROXIMATE */>();
#else
                    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
                    ckernel::sfpu::_top32_rm_init_();
#endif
                    top32_hold_addrmod();

                    for (std::uint32_t first = 0; first < top32_row_elements; first += ELEMENTS_PER_CHUNK)
                    {
                        const std::uint32_t num_faces = chunk_num_faces(first, top32_row_elements);
                        const bool is_first_chunk     = (first == 0);

                        const std::uint32_t value_tile = is_first_chunk ? VALUE_TILE : STAGE_VALUE_TILE;
                        const std::uint32_t index_tile = is_first_chunk ? INDEX_TILE : STAGE_INDEX_TILE;

                        copy_chunk_to_dest(value_tile, num_faces, math_format, math_format);
                        copy_chunk_to_dest(index_tile, num_faces, math_format, math_format);

                        if (is_first_chunk)
                        {
                            // Seeds the running top32.
                            sort_chunk(VALUE_TILE, DESCENDING);
                            continue;
                        }

                        // The staged chunk is rebuilt ASCENDING so that the two columns form one bitonic
                        // sequence for the across-tiles merge below.
                        top32_phases_steps(STAGE_VALUE_TILE, DESCENDING);
                        top32_merge(STAGE_VALUE_TILE, false /* across_tiles */);
                        top32_rebuild(STAGE_VALUE_TILE, ASCENDING, true /* skip_second */);

                        // Fold the staged top32 into the running one. across_tiles=true is what makes the
                        // merge read its second operand a whole tile (64 Dest rows) away.
                        top32_merge(VALUE_TILE, true /* across_tiles */);
                        top32_rebuild(VALUE_TILE, DESCENDING, true /* skip_second */);
                    }
                }

                top32_release_addrmod();

                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#if TOP32_PRE_SORTED_MODE
#pragma GCC pop_options
#endif

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res               = params.buffer_Res;
    const std::uint32_t top32_result_stride = params.TOP32_RESULT_STRIDE;
#else
    constexpr std::uint32_t top32_result_stride = TOP32_RESULT_STRIDE;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * TILE_NUM_FACES);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES);
        _llk_pack_dest_init_wrapper_<DST_SYNC, is_fp32_dest_acc_en, PackMode::Default>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            constexpr bool sync_with_math = PERF_RUN_TYPE == PerfRunType::L1_TO_L1;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                const std::uint32_t result_base = loop * top32_result_stride;
                if constexpr (sync_with_math)
                {
                    _llk_packer_wait_for_math_done_();
                }

                // The result is a COLUMN: one datum per Dest row, 32 rows of it. Narrowing the packer's
                // x count to a single datum is what turns that column into 32 contiguous L1 elements,
                // and is exactly what the consumer does before its two pack_tile calls.
                cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
                TTI_SETADCXX(p_setadc::PAC, 1 - 1, 0x0);

                _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(VALUE_TILE, L1_ADDRESS(buffer_Res[result_base]));
                _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(INDEX_TILE, L1_ADDRESS(buffer_Res[result_base + 1]));

                // Configuration writes must not race the asynchronous pack MOPs above.
                TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
                TTI_SETADCXX(p_setadc::PAC, FACE_C_DIM - 1, 0x0);
                cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(1);

                if constexpr (sync_with_math)
                {
                    _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
