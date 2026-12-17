// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>

#include "llk_defs.h"

// The tile and DEST geometry of ckernel_defs.h (TILE_R_DIM, TILE_C_DIM, DEST_NUM_TILES_FP16), restated so that this header needs only llk_defs.h.
// llk_unpack_AB_matmul.h, which includes both headers, static_asserts that the restated values equal those of ckernel_defs.h.
inline constexpr std::uint32_t matmul_tile_dim        = 32;
inline constexpr std::uint32_t matmul_dest_tiles_fp16 = 16;

// Default matmul unpack and math forms for the keys a kernel fixes at compile time: k steps per DEST section (one call
// per k step), math fidelity, DEST sync, 32-bit DEST and output format. Each entry is the form that, on the tt-llk
// matmul sweep, runs fastest with no configuration slower than main beyond noise: '.' per-row unpack and tile MOP,
// 'r' per-row unpack and row MOP, 'h' hoisted unpack and tile MOP, 'R' hoisted unpack and row MOP. One string per
// (k class, fidelity, sync, DEST width), one character per output format (Float16_b, Float16, Float32, Bfp8_b, Bfp4_b).
// An unknown k (0) or another output format takes '.', the forms main runs.
namespace ckernel
{
inline constexpr const char* matmul_forms_table[48] = {
    "....h", "r.r.R", "rrrrR", "..r.r", // k 1, LoFi
    ".R..R", "rr..R", "rrRrR", "rrrrr", // k 1, HiFi2
    "rr.rR", "rrrrR", "rrRrR", "rrrrr", // k 1, HiFi3
    "rR.rR", "rrrrR", "rrrrr", "rrrrr", // k 1, HiFi4
    "rh..R", "rrrrR", "RRrrR", "r.rrR", // k 2-4, LoFi
    "RRRRR", "rRrrR", "RRRRR", "rRrRR", // k 2-4, HiFi2
    "rRRrR", "rRrrR", "rRRRR", "rRRrR", // k 2-4, HiFi3
    "RRRRR", "RRRRR", "rrrrr", "rrrrr", // k 2-4, HiFi4
    "RRRRR", "RRRRR", "RRRRR", "RRrRR", // k 5+, LoFi
    "RRRRR", "RRRRR", "RRRRR", "RRRRR", // k 5+, HiFi2
    "RRRRR", "RRRRR", "RRRRR", "RRRRR", // k 5+, HiFi3
    "RRRRR", "RRRRR", "RrrRr", "rrrrr", // k 5+, HiFi4
};

// reuse_dir of a reuse_dir 0 init or call that keeps main's per-call rule: the call holds the operand its own ct_dim >= rt_dim picks (as 0 does in
// main) and the init records no direction (matmul_init_reuse_a), so the call does not read it and keeps the code main compiles for a block of
// constant ct_dim and rt_dim. Chosen at compile time by matmul_lib_reuse_dir; every other reuse_dir is unchanged.
constexpr std::uint32_t matmul_reuse_dir_per_call = 7;

// The reuse_dir a caller gives the lib: matmul_reuse_dir_per_call for reuse_dir 0 where main_dir (a kernel that keeps main's code size), else reuse_dir
template <std::uint32_t reuse_dir, bool main_dir>
inline constexpr std::uint32_t matmul_lib_reuse_dir = (main_dir && reuse_dir == 0) ? matmul_reuse_dir_per_call : reuse_dir;
static_assert(matmul_lib_reuse_dir<0, true> == matmul_reuse_dir_per_call, "main_dir keeps main's per-call rule at reuse_dir 0");
static_assert(matmul_lib_reuse_dir<0, false> == 0, "without main_dir the init's direction holds");
static_assert(matmul_lib_reuse_dir<3, true> == 3 && matmul_lib_reuse_dir<1, true> == 1, "only reuse_dir 0 changes");

// Reuse direction of a block: reuse_dir 0 holds in0 in SrcB and streams in1 through SrcA when ct_dim >= rt_dim (main's rule), 1 forces that
// direction and 2 the other one (in1 held in SrcA, in0 streamed through SrcB). 4 is the two-row scheme: two rows of in0 sit in the two banks
// of SrcB and every streamed in1 tile is multiplied with both (in0 held whatever the block); 6 the same with two columns of in1 in the two
// banks of SrcA. An odd held dimension ends on one held tile. A kernel fixes it at compile time with matmul_reuse_dir.
template <std::uint32_t reuse_dir>
constexpr bool matmul_two_row()
{
    static_assert(reuse_dir <= 4 || reuse_dir == 6 || reuse_dir == matmul_reuse_dir_per_call, "reuse_dir is 0, 1, 2, 3, 4, 6 or matmul_reuse_dir_per_call");
    return reuse_dir == 4 || reuse_dir == 6;
}

// reuse_dir 3 runs the default body with the held operand its init was given as held_a (0 holds in1, 1 holds in0, as ct_dim >= rt_dim does).
// Each thread's init (unpack and math) takes held_a as an argument, which for reuse_dir 3 is required (matmul_held_a_arg has no default
// there, so an init that is not given held_a does not compile on any thread or in any build), and keeps it, through matmul_init_held_a, in
// matmul_runtime_reuse_a, a per-thread cache that the calls of that thread read when they pass matmul_held_a_init; a call may instead pass
// held_a itself. The unpack and math inits of one matmul must be given the same held_a: each thread holds its own copy of the cache, and no
// thread can read the other's, so the agreement is the caller's (the compute API gives both threads the operand one expression names)
inline bool matmul_runtime_reuse_a = true;

template <std::uint32_t reuse_dir>
inline void matmul_init_held_a(const std::uint32_t held_a)
{
    if constexpr (reuse_dir == 3)
    {
        matmul_runtime_reuse_a = held_a != 0;
    }
}

template <std::uint32_t reuse_dir>
constexpr bool matmul_reuse_a(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    static_assert(reuse_dir <= 4 || reuse_dir == 6 || reuse_dir == matmul_reuse_dir_per_call, "reuse_dir is 0, 1, 2, 3, 4, 6 or matmul_reuse_dir_per_call");
    if constexpr (reuse_dir == 3)
    {
        return matmul_runtime_reuse_a;
    }
    else
    {
        return (reuse_dir == 0 || reuse_dir == matmul_reuse_dir_per_call) ? ct_dim >= rt_dim : (reuse_dir == 1 || reuse_dir == 4);
    }
}

// The direction of the MOPs the last matmul init of this thread programmed (matmul_reuse_a of the init's block): written by every matmul init
// in release builds too (except an init of matmul_reuse_dir_per_call), and read by the calls of reuse_dir 0, so a call whose block crosses
// ct_dim >= rt_dim keeps the direction of the MOP
inline bool matmul_init_reuse_a = true;

// What an init of this thread records for the calls of reuse_dir 0: nothing for matmul_reuse_dir_per_call, else the direction of its block
template <std::uint32_t reuse_dir>
inline void matmul_record_init_reuse_a(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    if constexpr (reuse_dir != matmul_reuse_dir_per_call)
    {
        matmul_init_reuse_a = matmul_reuse_a<reuse_dir>(ct_dim, rt_dim);
    }
}

// The held operand of a matmul call: held_a 0 holds in1, 1 in0, matmul_held_a_init the one the reuse_dir 3 init kept (read only for
// reuse_dir 3, so other directions fold it away). reuse_dir 0 holds the direction the init programmed (matmul_init_reuse_a).
constexpr std::uint32_t matmul_held_a_init = 2;

// The held operand argument of an init: required for reuse_dir 3 (no default, so omitting it does not compile), ignored and defaulted to
// matmul_held_a_init for the other directions, which hold what their rule picks
template <std::uint32_t reuse_dir>
struct matmul_held_a_arg
{
    std::uint32_t value = matmul_held_a_init;

    constexpr matmul_held_a_arg() = default;

    constexpr matmul_held_a_arg(const std::uint32_t held_a) : value(held_a)
    {
    }

    constexpr operator std::uint32_t() const
    {
        return value;
    }
};

template <>
struct matmul_held_a_arg<3>
{
    std::uint32_t value;

    matmul_held_a_arg() = delete;

    constexpr matmul_held_a_arg(const std::uint32_t held_a) : value(held_a)
    {
    }

    constexpr operator std::uint32_t() const
    {
        return value;
    }
};
template <std::uint32_t reuse_dir>
inline bool matmul_call_reuse_a(const std::uint32_t ct_dim, const std::uint32_t rt_dim, const std::uint32_t held_a)
{
    if constexpr (reuse_dir == 3)
    {
        return held_a == matmul_held_a_init ? matmul_runtime_reuse_a : held_a != 0;
    }
    else if constexpr (reuse_dir == 0)
    {
        return matmul_init_reuse_a;
    }
    else
    {
        return matmul_reuse_a<reuse_dir>(ct_dim, rt_dim);
    }
}

// The direction the block of a call picks by itself: reuse_dir 0 by ct_dim >= rt_dim, the other directions as matmul_call_reuse_a. Only an
// LLK_ASSERT reads it, against the direction the init recorded.
template <std::uint32_t reuse_dir>
inline bool matmul_call_block_reuse_a(const std::uint32_t ct_dim, const std::uint32_t rt_dim, const std::uint32_t held_a)
{
    if constexpr (reuse_dir == 0)
    {
        return matmul_reuse_a<0>(ct_dim, rt_dim);
    }
    else
    {
        return matmul_call_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a);
    }
}

// True for the formats that unpack at 32 bits per datum: Float32 and Tf32
constexpr bool matmul_format_is_32bit(const DataFormat f)
{
    return f == DataFormat::Float32 || f == DataFormat::Tf32;
}

// A LoFi kernel with a 32-bit operand beside a 16-bit or block float one, read from CBs 0 and 1, the in0 and in1 CBs of the production
// matmul kernels (other Float32 CBs of a kernel, as partials or flags, are not operands). Its plain calls at half sync take the run-time
// direction (matmul_api_reuse_dir 3), which holds the wider operand.
template <std::size_t N>
constexpr bool matmul_kernel_lofi_mix(const std::uint8_t (&formats)[N], const bool throttled = false)
{
    static_assert(N >= 2);
    const auto fast = [throttled](const DataFormat d)
    { return d == DataFormat::Float16 || d == DataFormat::Float16_b || (!throttled && (d == DataFormat::Bfp8_b || d == DataFormat::Bfp4_b)); };
    const DataFormat a = static_cast<DataFormat>(formats[0]);
    const DataFormat b = static_cast<DataFormat>(formats[1]);
    return (a == DataFormat::Float32 && fast(b)) || (b == DataFormat::Float32 && fast(a));
}

// The kernels whose plain matmul_block calls run the ttsync unpack (formats: every CB format of the kernel): not LoFi (its blocks go by the cell rule of
// matmul_kernel_ttsync_block), and above LoFi except the
// classes where a production block measured slower under ttsync: HiFi4 at full sync with a 32-bit DEST, half sync
// without a 32-bit DEST in a kernel holding Bfp8_b, and with a 32-bit DEST and a 32-bit format HiFi2 at either sync and HiFi3 at full
// sync holding Bfp8_b.
template <std::size_t N>
constexpr bool matmul_kernel_ttsync(const MathFidelity fidelity, const bool full_sync, const bool fp32_dest, const std::uint8_t (&formats)[N])
{
    // LoFi: the cell rule (matmul_kernel_ttsync_block) picks the blocks the ttsync unpack serves; a kernel-wide rule enabled the hardware
    // for polling blocks too
    if (fidelity == MathFidelity::LoFi || (fidelity == MathFidelity::HiFi4 && full_sync && fp32_dest))
    {
        return false;
    }
    bool bfp8 = false, wide = false;
    for (const std::uint8_t f : formats)
    {
        bfp8 = bfp8 || f == static_cast<std::uint8_t>(DataFormat::Bfp8_b);
        wide = wide || matmul_format_is_32bit(static_cast<DataFormat>(f));
    }
    if (!full_sync && !fp32_dest && bfp8)
    {
        return false;
    }
    if (fp32_dest && wide && (fidelity == MathFidelity::HiFi2 || (fidelity == MathFidelity::HiFi3 && full_sync && bfp8)))
    {
        return false;
    }
    return true;
}
constexpr bool matmul_format_is_16bit(const DataFormat f)
{
    return f == DataFormat::Float16 || f == DataFormat::Float16_b;
}

// Under a static throttle the math is the bound and a held 32-bit operand against Bfp8_b or Bfp4_b reads slower
constexpr bool matmul_format_streams_fast(const DataFormat f, const bool throttled = false)
{
    return matmul_format_is_16bit(f) || (!throttled && (f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b));
}

// Whether a LoFi block of these operands may hold either one (matmul_reuse_dir's directions 1 and 2); any other pair runs direction 0
constexpr bool matmul_operands_reorder(const DataFormat in0, const DataFormat in1, const bool throttled = false)
{
    return (matmul_format_is_32bit(in1) && matmul_format_streams_fast(in0, throttled)) ||
           (matmul_format_is_32bit(in0) && matmul_format_streams_fast(in1, throttled));
}

// A 32-bit tile takes twice the unpacker cycles of a 16-bit or Bfp8_b / Bfp4_b one (32 against 64 datums per cycle), and the streamed operand
// is unpacked once per output tile, the held one once per row: with one operand of 32 bits and the other of 16 bits or Bfp8_b / Bfp4_b at LoFi
// the block holds the 32-bit operand and streams the other, which halves the unpack stream of a block of 4 tiles or more where the held operand
// is reused (>= 2 rows or columns). The default direction already does it when the 32-bit operand is in0 and ct_dim >= rt_dim, or in1 and
// ct_dim < rt_dim.
// A Float32 x Float32 LoFi block is bound by the unpack of its 32-bit tiles; with two rows of in0 in the two SrcB banks each in1 tile is
// unpacked once for two rows (rt_dim + rt_dim * ct_dim / 2 tiles a block instead of the default direction's).
// pack_bound: half sync with a Float32 output, where the pack is the bound and the cell measured slower
// two_row_off: the blocks the two-row scheme does not serve or reads slower on: a static throttle, tiles other than 32x32, half sync with
// a Float32 output and one k step
// throttled: a static throttle, which keeps the default direction against a block float operand
constexpr std::uint32_t matmul_reuse_dir(
    const MathFidelity fidelity,
    const DataFormat in0,
    const DataFormat in1,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const bool pack_bound  = false,
    const bool two_row_off = true,
    const bool throttled   = false)
{
    if (fidelity == MathFidelity::LoFi && !two_row_off && in0 == DataFormat::Float32 && in1 == DataFormat::Float32 && ct_dim >= 2 && rt_dim >= 2)
    {
        // two columns of in1 held where the block is narrower than tall, else two rows of in0 (even held dimension: the measured blocks)
        if (ct_dim < rt_dim && (ct_dim % 2) == 0)
        {
            return 6;
        }
        if ((rt_dim % 2) == 0)
        {
            return 4;
        }
    }
    if (fidelity != MathFidelity::LoFi || pack_bound || ct_dim * rt_dim < 4)
    {
        return 0;
    }
    if (matmul_format_is_32bit(in1) && matmul_format_streams_fast(in0, throttled) && ct_dim >= rt_dim && rt_dim >= 2)
    {
        return 2;
    }
    if (matmul_format_is_32bit(in0) && matmul_format_streams_fast(in1, throttled) && ct_dim < rt_dim && ct_dim >= 2)
    {
        return 1;
    }
    return 0;
}

template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest, std::uint32_t kt_per_section, DataFormat out_format>
constexpr char matmul_default_form()
{
    constexpr int fmt = out_format == DataFormat::Float16_b ? 0
                        : out_format == DataFormat::Float16 ? 1
                        : out_format == DataFormat::Float32 ? 2
                        : out_format == DataFormat::Bfp8_b  ? 3
                        : out_format == DataFormat::Bfp4_b  ? 4
                                                            : -1;
    if constexpr (kt_per_section == 0)
    {
        return '.'; // main's unpack and math form (opt-ins by their own rules), also for the output formats that key a forced form below
    }
    else if constexpr (out_format == DataFormat::Bfp2_b)
    {
        return 'h'; // forced forms (matmul_forced_form_cells): block float 2 bit formats are not matmul outputs
    }
    else if constexpr (out_format == DataFormat::Bfp2)
    {
        return 'R';
    }
    else if constexpr (out_format == DataFormat::Bfp4)
    {
        return 'r';
    }
    else if constexpr (fmt < 0)
    {
        return '.';
    }
    else
    {
        constexpr std::uint32_t k_class = kt_per_section == 1 ? 0 : (kt_per_section <= 4 ? 1 : 2);
        constexpr std::uint32_t fid     = math_fidelity == MathFidelity::LoFi    ? 0
                                          : math_fidelity == MathFidelity::HiFi2 ? 1
                                          : math_fidelity == MathFidelity::HiFi3 ? 2
                                                                                 : 3;
        return matmul_forms_table[((k_class * 4 + fid) * 2 + (dst_sync == DstSync::SyncFull ? 1 : 0)) * 2 + (fp32_dest ? 1 : 0)][fmt];
    }
}

// The plain calls the kernel-wide row form keeps on the tile MOP at HiFi2 half sync with a 32-bit DEST, which the front end moves to
// the row form from kt 2: a constant-block kernel without a constant kt-1 block, and a run-time-block one by its call's kt_dim (bmm
// blocks gain from kt 2; a kt-1 block reads slower on the row form)
constexpr bool matmul_hifi2_half_wide(const MathFidelity fidelity, const bool half_sync, const bool fp32_dest, const bool may_pack_32bit)
{
    return fidelity == MathFidelity::HiFi2 && half_sync && fp32_dest && may_pack_32bit;
}

// The math form of a call that keys no k steps per DEST section (a plain matmul_block), from constants of the whole kernel so its init
// and calls agree: the row form above LoFi, whose plain calls may take another reuse direction, but at HiFi2 half sync with a 32-bit DEST
// where a section may pack to Float32.
template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest>
constexpr bool matmul_plain_row_form(const bool may_pack_32bit)
{
    return math_fidelity != MathFidelity::LoFi && !(math_fidelity == MathFidelity::HiFi2 && dst_sync == DstSync::SyncHalf && fp32_dest && may_pack_32bit);
}

// Half sync tile MOP cells where the HiFi phase end op can ride on the last MVMUL (end_fold): HiFi4, and HiFi3 with a 16-bit DEST except Bfp8_b in0 against
// Float16_b in1 into Float32, both when the operand formats and the k steps of a section are given (main's form, unknown k, takes no fold); HiFi2 with a 16-bit
// DEST and one k step per section, Float16_b or Bfp8_b output. At LoFi, at HiFi3 with a 32-bit DEST and elsewhere at HiFi2 releasing the held
// source earlier reads slower.
template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest, std::uint32_t kt_per_section, DataFormat out_format, DataFormat in0 = DataFormat::Invalid, DataFormat in1 = DataFormat::Invalid>
constexpr bool matmul_half_end_fold()
{
    constexpr bool known_operands = in0 != DataFormat::Invalid && in1 != DataFormat::Invalid;
    return dst_sync == DstSync::SyncHalf && ((math_fidelity == MathFidelity::HiFi2 && !fp32_dest && kt_per_section == 1 &&
                                              (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b)) ||
                                             (kt_per_section != 0 && known_operands && math_fidelity == MathFidelity::HiFi4) ||
                                             (kt_per_section != 0 && known_operands && math_fidelity == MathFidelity::HiFi3 && !fp32_dest &&
                                              !(in0 == DataFormat::Bfp8_b && in1 == DataFormat::Float16_b && out_format == DataFormat::Float32)));
}

// Cells of the grid sweep (every out_subblock h x w at 1 to 8 k steps, one long k, the packer L1 accumulate block and static throttle) where
// the keyed forms read slower than main's: they keep main's unpack and math form. A cell is the fidelity, half
// sync, 32-bit DEST accumulate, in1, in0 and output format, the block (rt x ct), the k steps of the block, the static throttle level and whether the packer
// L1 accumulates.
struct matmul_grid_main_cell
{
    MathFidelity fidelity;
    bool half_sync;
    bool fp32_acc;
    DataFormat in1;
    DataFormat in0;
    DataFormat out;
    std::uint8_t rt, ct, kt, throttle;
    bool l1_acc;
    std::uint8_t nb;
};

// The large grid table (matmul_grid_main_cells) holds one 64-bit literal per cell, hex digits per field (layout above the table): every kernel
// parses this header, and a literal parses much faster than an aggregate row. The other cell tables are arrays of their cell structs. A key
// field that does not fit its digits is in no cell.
constexpr bool matmul_cell_digits(const std::uint32_t v, const std::uint32_t digits)
{
    return v < (1u << (4 * digits));
}

// clang-format off
// Sorted by value (the cells are searched by bisection and checked strictly increasing below); the number after a cell is its group, none for
// the cells of the first block, which has no note:
//   1: LLK-only space where the keyed forms read slower than main's
//   2: LoFi, 32-bit DEST accumulate, a 1x4 block of a Float16 in1 against a Bfp8 in0 to Bfp8 over 3 k steps: the keyed forms and the closed block pack read behind main, main's form with the per-tile pack reads level with it; LoFi, 16-bit DEST, a 2x4 block of a Float16_b in1 against a Bfp4_b in0 to Bfp8_b over 8 k steps at throttle 2: behind, main's form and per-tile pack level
//   3: Full sync 1x1 blocks of Float16_b or Bfp8_b: re-initialised before every call, the keyed forms read behind main's
//   4: Half sync 1x1 blocks the llkx sweep read slower than main on the keyed forms
//   5: the rest of the space where the rows form of the keyed unpack and math reads behind main's tile form: mostly LoFi at half sync, blocks of 1 to 8 tiles, 1 to 32 k steps, 16-bit or 32-bit DEST
//   6: 8-bit integer operands to Int32 at half sync, 1x1x1
// fidelity, l1_acc | half_sync, fp32_acc | in1 | in0 | out | rt, ct | kt | throttle, nb
inline constexpr std::uint64_t matmul_grid_main_cells[] = {
    0x00'00'05'05'05'11'01'01, // 3
    0x00'00'05'05'05'11'04'01, // 3
    0x00'00'05'06'05'17'20'01,
    0x00'00'05'06'05'27'0f'01, // 5
    0x00'00'05'06'05'27'20'01,
    0x00'00'05'06'06'17'08'01,
    0x00'00'05'06'06'17'20'01,
    0x00'00'05'06'06'27'08'01,
    0x00'00'05'06'06'27'0f'01, // 5
    0x00'00'05'06'06'27'20'01,
    0x00'00'05'06'07'17'08'01,
    0x00'00'05'06'07'17'20'01,
    0x00'00'05'06'07'27'08'01,
    0x00'00'05'06'07'27'0f'01, // 5
    0x00'00'05'06'07'27'20'01,
    0x00'00'05'07'07'11'01'01,
    0x00'00'06'06'06'11'01'01, // 3
    0x00'00'06'06'06'11'04'01, // 3
    0x00'01'07'00'00'21'20'01,
    0x00'10'00'00'00'12'04'01, // 5
    0x00'10'00'00'00'15'03'01, // 5
    0x00'10'00'00'00'15'04'01, // 5
    0x00'10'00'00'00'16'03'01, // 5
    0x00'10'00'00'00'16'04'01, // 5
    0x00'10'00'00'00'17'03'01, // 5
    0x00'10'00'00'00'17'04'01, // 5
    0x00'10'00'00'00'18'03'01, // 5
    0x00'10'00'00'00'18'04'01, // 5
    0x00'10'00'00'00'21'03'01, // 5
    0x00'10'00'00'00'21'04'01, // 5
    0x00'10'00'00'00'21'05'01, // 5
    0x00'10'00'00'00'21'08'01, // 5
    0x00'10'00'00'00'21'20'01, // 5
    0x00'10'00'00'00'22'03'01, // 5
    0x00'10'00'00'00'22'04'01, // 5
    0x00'10'00'00'00'23'03'01, // 5
    0x00'10'00'00'00'23'04'01, // 5
    0x00'10'00'00'00'24'03'01, // 5
    0x00'10'00'00'00'24'04'01, // 5
    0x00'10'00'00'00'32'03'01, // 5
    0x00'10'00'00'00'32'04'01, // 5
    0x00'10'00'00'00'32'08'01, // 5
    0x00'10'00'00'00'32'20'01, // 5
    0x00'10'00'00'00'41'03'01, // 5
    0x00'10'00'00'00'41'04'01, // 5
    0x00'10'00'00'00'41'08'01, // 5
    0x00'10'00'00'00'41'20'01, // 5
    0x00'10'00'00'00'42'03'01, // 5
    0x00'10'00'00'00'42'04'01, // 5
    0x00'10'00'00'00'42'08'01, // 5
    0x00'10'00'00'00'42'20'01, // 5
    0x00'10'00'00'00'51'03'01, // 5
    0x00'10'00'00'00'51'04'01, // 5
    0x00'10'00'00'00'51'08'01, // 5
    0x00'10'00'00'00'51'20'01, // 5
    0x00'10'00'00'00'61'03'01, // 5
    0x00'10'00'00'00'61'08'01, // 5
    0x00'10'00'00'00'61'20'01, // 5
    0x00'10'00'00'00'71'03'01, // 5
    0x00'10'00'00'00'71'04'01, // 5
    0x00'10'00'00'00'71'08'01, // 5
    0x00'10'00'00'00'71'20'01, // 5
    0x00'10'00'00'05'12'04'01, // 5
    0x00'10'00'00'06'21'05'01, // 5
    0x00'10'00'00'06'22'20'01, // 5
    0x00'10'00'00'06'31'05'01, // 5
    0x00'10'00'00'06'31'07'01, // 5
    0x00'10'00'00'06'31'08'01,
    0x00'10'00'00'06'31'20'01,
    0x00'10'00'00'06'32'08'01,
    0x00'10'00'00'06'32'20'01,
    0x00'10'00'00'07'12'05'01, // 5
    0x00'10'00'00'07'15'04'01, // 5
    0x00'10'00'00'07'16'04'01, // 5
    0x00'10'00'00'07'16'05'01, // 5
    0x00'10'00'00'07'17'04'01, // 5
    0x00'10'00'00'07'17'05'01, // 5
    0x00'10'00'00'07'21'03'01, // 5
    0x00'10'00'00'07'22'03'01, // 5
    0x00'10'00'00'07'22'08'01,
    0x00'10'00'00'07'23'03'01,
    0x00'10'00'00'07'23'04'01, // 5
    0x00'10'00'00'07'23'08'01,
    0x00'10'00'00'07'24'02'01, // 5
    0x00'10'00'00'07'24'04'01, // 5
    0x00'10'00'00'07'24'05'01, // 5
    0x00'10'00'00'07'24'0f'01, // 5
    0x00'10'00'00'07'24'20'01,
    0x00'10'00'00'07'31'01'01, // 5
    0x00'10'00'00'07'31'03'01,
    0x00'10'00'00'07'32'02'01, // 5
    0x00'10'00'00'07'32'03'01,
    0x00'10'00'00'07'32'08'01,
    0x00'10'00'00'07'32'20'01,
    0x00'10'00'00'07'41'01'01,
    0x00'10'00'00'07'41'01'21, // 1
    0x00'10'00'00'07'42'02'01, // 5
    0x00'10'00'00'07'42'03'01,
    0x00'10'00'00'07'42'08'01,
    0x00'10'00'00'07'42'20'01,
    0x00'10'00'00'07'71'02'01, // 5
    0x00'10'00'00'0f'71'01'01, // 5
    0x00'10'00'05'00'15'03'01, // 5
    0x00'10'00'05'00'15'04'01, // 5
    0x00'10'00'05'00'16'03'01, // 5
    0x00'10'00'05'00'16'04'01, // 5
    0x00'10'00'05'00'17'03'01, // 5
    0x00'10'00'05'00'18'03'01, // 5
    0x00'10'00'05'00'18'04'01, // 5
    0x00'10'00'05'00'22'03'01, // 5
    0x00'10'00'05'00'23'03'01, // 5
    0x00'10'00'05'00'24'03'01, // 5
    0x00'10'00'05'00'61'03'01, // 5
    0x00'10'00'05'00'81'03'01, // 5
    0x00'10'00'05'05'12'04'01, // 5
    0x00'10'00'05'05'23'03'41, // 5
    0x00'10'00'05'06'12'02'01, // 5
    0x00'10'00'05'06'12'08'01,
    0x00'10'00'05'06'16'20'01,
    0x00'10'00'05'06'17'01'01,
    0x00'10'00'05'07'12'04'01, // 5
    0x00'10'00'05'07'15'04'01, // 5
    0x00'10'00'05'07'16'04'01, // 5
    0x00'10'00'05'07'16'05'01, // 5
    0x00'10'00'05'07'17'01'01,
    0x00'10'00'05'07'17'04'01, // 5
    0x00'10'00'05'07'17'05'01, // 5
    0x00'10'00'05'07'18'05'01, // 5
    0x00'10'00'05'07'41'01'01, // 5
    0x00'10'00'05'07'42'01'01,
    0x00'10'00'05'07'51'01'01,
    0x00'10'00'05'07'61'01'01, // 5
    0x00'10'00'05'07'71'01'01,
    0x00'10'00'05'07'81'01'01, // 5
    0x00'10'00'06'00'12'03'01, // 5
    0x00'10'00'06'00'12'04'01, // 5
    0x00'10'00'06'00'15'03'01, // 5
    0x00'10'00'06'00'15'04'01, // 5
    0x00'10'00'06'00'16'03'01, // 5
    0x00'10'00'06'00'16'05'01, // 5
    0x00'10'00'06'00'17'02'01, // 5
    0x00'10'00'06'00'17'03'01,
    0x00'10'00'06'00'17'04'01, // 5
    0x00'10'00'06'00'17'05'01, // 5
    0x00'10'00'06'00'21'08'01,
    0x00'10'00'06'00'21'08'21, // 1
    0x00'10'00'06'00'21'0f'01, // 5
    0x00'10'00'06'00'21'20'01,
    0x00'10'00'06'00'22'03'01, // 5
    0x00'10'00'06'00'24'03'01, // 5
    0x00'10'00'06'00'24'04'01, // 5
    0x00'10'00'06'00'32'03'01, // 5
    0x00'10'00'06'00'42'03'01, // 5
    0x00'10'00'06'00'51'03'01, // 5
    0x00'10'00'06'00'61'03'01, // 5
    0x00'10'00'06'05'12'05'01, // 5
    0x00'10'00'06'05'16'20'01,
    0x00'10'00'06'05'21'08'01,
    0x00'10'00'06'05'21'0f'01, // 5
    0x00'10'00'06'05'21'20'01,
    0x00'10'00'06'06'13'05'01, // 5
    0x00'10'00'06'06'16'20'01,
    0x00'10'00'06'06'21'08'01,
    0x00'10'00'06'06'21'08'41,
    0x00'10'00'06'06'21'0f'01, // 5
    0x00'10'00'06'06'21'20'01,
    0x00'10'00'06'07'12'04'01, // 5
    0x00'10'00'06'07'12'05'01, // 5
    0x00'10'00'06'07'16'20'01,
    0x00'10'00'06'07'21'08'01,
    0x00'10'00'06'07'21'0f'01, // 5
    0x00'10'00'06'07'21'20'01,
    0x00'10'00'06'07'32'01'01,
    0x00'10'00'06'07'32'03'11,
    0x00'10'00'06'07'41'01'01,
    0x00'10'00'06'07'51'01'01,
    0x00'10'00'06'07'61'01'01,
    0x00'10'00'06'07'71'01'01,
    0x00'10'00'06'0f'21'08'01, // 1
    0x00'10'00'07'00'12'05'01, // 5
    0x00'10'00'07'00'12'08'01,
    0x00'10'00'07'00'13'20'01,
    0x00'10'00'07'00'15'03'01, // 5
    0x00'10'00'07'00'15'03'31, // 5
    0x00'10'00'07'00'15'08'01, // 5
    0x00'10'00'07'00'15'20'01, // 5
    0x00'10'00'07'00'16'03'01, // 5
    0x00'10'00'07'00'16'08'01, // 5
    0x00'10'00'07'00'16'20'01, // 5
    0x00'10'00'07'00'17'03'01, // 5
    0x00'10'00'07'00'18'03'01, // 5
    0x00'10'00'07'00'18'08'01, // 5
    0x00'10'00'07'00'18'20'01, // 5
    0x00'10'00'07'00'21'03'01, // 5
    0x00'10'00'07'00'22'05'01, // 5
    0x00'10'00'07'00'22'08'01,
    0x00'10'00'07'00'23'20'01, // 5
    0x00'10'00'07'00'32'03'01, // 5
    0x00'10'00'07'00'32'04'01, // 5
    0x00'10'00'07'00'41'04'01, // 5
    0x00'10'00'07'00'51'03'01, // 5
    0x00'10'00'07'00'61'03'01, // 5
    0x00'10'00'07'00'71'03'01, // 5
    0x00'10'00'07'00'81'03'01, // 5
    0x00'10'00'07'05'13'05'01, // 5
    0x00'10'00'07'05'13'08'01,
    0x00'10'00'07'05'13'08'11,
    0x00'10'00'07'05'13'20'01,
    0x00'10'00'07'05'22'03'01,
    0x00'10'00'07'05'23'20'01, // 5
    0x00'10'00'07'06'12'08'01,
    0x00'10'00'07'06'13'20'01,
    0x00'10'00'07'06'14'08'01,
    0x00'10'00'07'06'15'08'01,
    0x00'10'00'07'06'15'20'01,
    0x00'10'00'07'06'16'08'01,
    0x00'10'00'07'06'23'08'01,
    0x00'10'00'07'06'23'20'01,
    0x00'10'00'07'06'61'03'01, // 5
    0x00'10'00'07'06'71'20'01, // 5
    0x00'10'00'07'07'12'02'01, // 5
    0x00'10'00'07'07'12'03'01,
    0x00'10'00'07'07'13'01'01,
    0x00'10'00'07'07'13'04'01, // 5
    0x00'10'00'07'07'13'08'01,
    0x00'10'00'07'07'13'20'01,
    0x00'10'00'07'07'14'02'01, // 5
    0x00'10'00'07'07'14'03'01,
    0x00'10'00'07'07'15'01'01, // 5
    0x00'10'00'07'07'15'02'01, // 5
    0x00'10'00'07'07'15'03'01,
    0x00'10'00'07'07'15'04'01, // 5
    0x00'10'00'07'07'16'05'01, // 5
    0x00'10'00'07'07'16'08'01,
    0x00'10'00'07'07'16'20'01,
    0x00'10'00'07'07'17'01'01,
    0x00'10'00'07'07'17'03'01,
    0x00'10'00'07'07'17'04'01, // 5
    0x00'10'00'07'07'17'05'01, // 5
    0x00'10'00'07'07'17'20'01,
    0x00'10'00'07'07'18'02'01, // 5
    0x00'10'00'07'07'18'03'01,
    0x00'10'00'07'07'18'08'01, // 5
    0x00'10'00'07'07'18'20'01,
    0x00'10'00'07'07'22'01'01,
    0x00'10'00'07'07'23'01'01,
    0x00'10'00'07'07'23'03'01, // 5
    0x00'10'00'07'07'24'05'01, // 5
    0x00'10'00'07'07'24'08'11,
    0x00'10'00'07'07'24'0f'01, // 5
    0x00'10'00'07'07'31'01'01,
    0x00'10'00'07'07'41'01'01, // 5
    0x00'10'00'07'07'51'01'01,
    0x00'10'00'07'07'61'01'01,
    0x00'10'00'07'07'71'01'01, // 5
    0x00'10'00'0f'07'14'01'01, // 1
    0x00'10'01'01'00'11'01'01, // 4
    0x00'10'01'01'00'18'03'01, // 5
    0x00'10'01'01'00'24'04'01, // 5
    0x00'10'01'01'06'32'02'01, // 5
    0x00'10'01'02'00'11'01'01, // 4
    0x00'10'02'02'00'11'01'01, // 4
    0x00'10'02'02'00'61'03'01, // 5
    0x00'10'02'02'02'21'08'01, // 5
    0x00'10'05'00'00'11'01'01,
    0x00'10'05'00'00'13'03'01, // 5
    0x00'10'05'00'00'13'04'01, // 5
    0x00'10'05'00'00'15'03'01, // 5
    0x00'10'05'00'00'18'03'01, // 5
    0x00'10'05'00'00'23'03'01, // 5
    0x00'10'05'00'00'32'03'01, // 5
    0x00'10'05'00'00'32'05'01, // 5
    0x00'10'05'00'00'32'08'01, // 5
    0x00'10'05'00'00'32'20'01, // 5
    0x00'10'05'00'00'42'03'01, // 5
    0x00'10'05'00'00'42'08'01, // 5
    0x00'10'05'00'00'42'20'01, // 5
    0x00'10'05'00'00'51'03'01, // 5
    0x00'10'05'00'00'51'08'01, // 5
    0x00'10'05'00'00'51'20'01, // 5
    0x00'10'05'00'00'61'03'01, // 5
    0x00'10'05'00'00'61'08'01, // 5
    0x00'10'05'00'00'61'20'01, // 5
    0x00'10'05'00'00'71'03'01, // 5
    0x00'10'05'00'00'71'08'01, // 5
    0x00'10'05'00'00'71'20'01, // 5
    0x00'10'05'00'00'81'03'01, // 5
    0x00'10'05'00'00'81'08'01, // 5
    0x00'10'05'00'00'81'20'01, // 5
    0x00'10'05'00'06'12'05'01, // 5
    0x00'10'05'00'06'12'08'01, // 5
    0x00'10'05'00'06'12'20'01, // 5
    0x00'10'05'00'06'14'03'01, // 5
    0x00'10'05'00'06'14'08'01,
    0x00'10'05'00'06'15'03'41,
    0x00'10'05'00'06'17'03'01,
    0x00'10'05'00'06'17'08'01,
    0x00'10'05'00'06'21'03'01,
    0x00'10'05'00'06'23'03'01,
    0x00'10'05'00'06'23'05'01, // 5
    0x00'10'05'00'06'23'20'01,
    0x00'10'05'00'06'24'03'01,
    0x00'10'05'00'07'16'01'01, // 5
    0x00'10'05'00'07'21'03'01,
    0x00'10'05'00'07'24'01'01, // 5
    0x00'10'05'05'00'13'03'01, // 5
    0x00'10'05'05'00'13'04'01, // 5
    0x00'10'05'05'00'14'03'01, // 5
    0x00'10'05'05'00'14'04'01, // 5
    0x00'10'05'05'00'15'02'01, // 5
    0x00'10'05'05'00'15'03'01, // 5
    0x00'10'05'05'00'15'03'41, // 5
    0x00'10'05'05'00'15'04'01, // 5
    0x00'10'05'05'00'16'02'01, // 5
    0x00'10'05'05'00'17'02'01, // 5
    0x00'10'05'05'00'18'03'01, // 5
    0x00'10'05'05'00'18'04'01, // 5
    0x00'10'05'05'00'24'03'01, // 5
    0x00'10'05'05'00'24'04'01, // 5
    0x00'10'05'05'00'41'03'01, // 5
    0x00'10'05'05'00'41'04'01, // 5
    0x00'10'05'05'00'42'03'01, // 5
    0x00'10'05'05'00'42'04'01, // 5
    0x00'10'05'05'00'61'03'01, // 5
    0x00'10'05'05'00'81'03'01, // 5
    0x00'10'05'05'06'12'08'01, // 5
    0x00'10'05'05'06'12'20'01, // 5
    0x00'10'05'05'06'14'03'01,
    0x00'10'05'05'06'14'08'01,
    0x00'10'05'05'06'15'03'01,
    0x00'10'05'05'06'17'02'01, // 5
    0x00'10'05'05'06'17'03'01,
    0x00'10'05'05'06'17'08'01,
    0x00'10'05'05'06'18'02'01, // 5
    0x00'10'05'05'06'18'03'01,
    0x00'10'05'05'06'18'08'01,
    0x00'10'05'05'06'23'08'01,
    0x00'10'05'05'06'23'20'01,
    0x00'10'05'05'06'24'02'01, // 5
    0x00'10'05'05'06'24'03'01,
    0x00'10'05'05'06'24'08'01,
    0x00'10'05'05'06'32'05'01, // 5
    0x00'10'05'05'06'32'07'01, // 5
    0x00'10'05'05'06'42'04'01, // 5
    0x00'10'05'06'00'11'01'01, // 5
    0x00'10'05'06'00'14'02'01, // 5
    0x00'10'05'06'00'15'02'01, // 5
    0x00'10'05'06'00'15'08'01,
    0x00'10'05'06'00'16'02'01, // 5
    0x00'10'05'06'00'17'02'01, // 5
    0x00'10'05'06'00'17'08'01,
    0x00'10'05'06'00'18'02'01, // 5
    0x00'10'05'06'00'24'02'01, // 5
    0x00'10'05'06'00'31'03'01, // 5
    0x00'10'05'06'00'31'07'01, // 5
    0x00'10'05'06'00'31'08'01,
    0x00'10'05'06'00'31'20'01,
    0x00'10'05'06'00'32'03'01, // 5
    0x00'10'05'06'05'15'02'01, // 5
    0x00'10'05'06'05'15'03'01, // 5
    0x00'10'05'06'05'15'04'01, // 5
    0x00'10'05'06'05'15'08'01,
    0x00'10'05'06'05'15'20'01,
    0x00'10'05'06'05'17'04'01, // 5
    0x00'10'05'06'05'17'05'01, // 5
    0x00'10'05'06'05'17'08'01,
    0x00'10'05'06'05'17'20'01,
    0x00'10'05'06'05'31'07'01, // 5
    0x00'10'05'06'05'31'08'01,
    0x00'10'05'06'05'31'20'01,
    0x00'10'05'06'06'13'05'01, // 5
    0x00'10'05'06'06'14'03'01,
    0x00'10'05'06'06'14'08'01,
    0x00'10'05'06'06'18'03'01,
    0x00'10'05'06'06'18'08'01,
    0x00'10'05'06'06'23'03'01,
    0x00'10'05'06'06'23'08'01,
    0x00'10'05'06'06'24'03'01,
    0x00'10'05'06'06'24'08'01,
    0x00'10'05'06'06'24'20'01,
    0x00'10'05'06'07'15'02'01, // 5
    0x00'10'05'06'07'15'03'01,
    0x00'10'05'06'07'15'04'01, // 5
    0x00'10'05'06'07'15'05'01, // 5
    0x00'10'05'06'07'15'08'01,
    0x00'10'05'06'07'15'20'01,
    0x00'10'05'06'07'16'03'01,
    0x00'10'05'06'07'17'08'01,
    0x00'10'05'06'07'17'20'01,
    0x00'10'05'06'07'31'07'01, // 5
    0x00'10'05'06'07'31'08'01,
    0x00'10'05'06'07'31'20'01,
    0x00'10'05'07'00'14'03'01, // 5
    0x00'10'05'07'00'15'03'01, // 5
    0x00'10'05'07'00'16'03'01, // 5
    0x00'10'05'07'00'17'03'01, // 5
    0x00'10'05'07'00'18'03'01, // 5
    0x00'10'05'07'00'23'03'01, // 5
    0x00'10'05'07'00'24'03'01, // 5
    0x00'10'05'07'00'24'04'01, // 5
    0x00'10'05'07'00'31'03'01, // 5
    0x00'10'05'07'00'32'03'01, // 5
    0x00'10'05'07'00'32'04'01, // 5
    0x00'10'05'07'00'42'03'01, // 5
    0x00'10'05'07'00'51'03'01, // 5
    0x00'10'05'07'00'61'03'01, // 5
    0x00'10'05'07'00'71'03'01, // 5
    0x00'10'05'07'00'81'03'01, // 5
    0x00'10'05'07'06'12'08'01, // 5
    0x00'10'05'07'06'12'20'01, // 5
    0x00'10'05'07'06'14'03'01,
    0x00'10'05'07'06'14'08'01,
    0x00'10'05'07'06'18'03'01,
    0x00'10'05'07'06'21'05'01, // 5
    0x00'10'05'07'06'21'0f'01, // 5
    0x00'10'05'07'06'23'08'01,
    0x00'10'05'07'06'24'03'01,
    0x00'10'05'07'06'24'08'01,
    0x00'10'05'07'06'24'08'21, // 2
    0x00'10'05'07'06'24'20'01,
    0x00'10'05'07'06'32'04'01, // 5
    0x00'10'05'07'06'32'07'01, // 5
    0x00'10'05'07'06'61'03'01, // 5
    0x00'10'05'07'06'71'20'01, // 5
    0x00'10'06'00'00'12'03'41, // 5
    0x00'10'06'00'00'16'02'01, // 5
    0x00'10'06'00'00'21'08'01, // 5
    0x00'10'06'00'00'21'20'01, // 5
    0x00'10'06'00'00'31'03'01, // 5
    0x00'10'06'00'00'31'05'01, // 5
    0x00'10'06'00'00'31'07'01, // 5
    0x00'10'06'00'00'31'08'01, // 5
    0x00'10'06'00'00'31'20'01, // 5
    0x00'10'06'00'00'32'03'01, // 5
    0x00'10'06'00'00'32'05'01, // 5
    0x00'10'06'00'00'32'07'01, // 5
    0x00'10'06'00'00'32'08'01, // 5
    0x00'10'06'00'00'32'20'01, // 5
    0x00'10'06'00'00'41'03'01, // 5
    0x00'10'06'00'00'41'04'01, // 5
    0x00'10'06'00'00'41'05'01, // 5
    0x00'10'06'00'00'41'08'01, // 5
    0x00'10'06'00'00'41'20'01, // 5
    0x00'10'06'00'00'42'03'01, // 5
    0x00'10'06'00'00'42'04'01, // 5
    0x00'10'06'00'00'42'05'01, // 5
    0x00'10'06'00'00'42'08'01, // 5
    0x00'10'06'00'00'42'20'01, // 5
    0x00'10'06'00'00'51'03'01, // 5
    0x00'10'06'00'00'51'08'01, // 5
    0x00'10'06'00'00'51'20'01, // 5
    0x00'10'06'00'00'61'03'01, // 5
    0x00'10'06'00'00'61'08'01,
    0x00'10'06'00'00'61'20'01,
    0x00'10'06'00'00'71'03'01, // 5
    0x00'10'06'00'00'81'08'01,
    0x00'10'06'00'00'81'20'01,
    0x00'10'06'00'05'13'02'01, // 5
    0x00'10'06'00'05'31'08'01, // 5
    0x00'10'06'00'05'31'20'01, // 5
    0x00'10'06'00'05'61'08'01,
    0x00'10'06'00'05'61'20'01,
    0x00'10'06'00'05'81'08'01,
    0x00'10'06'00'05'81'20'01,
    0x00'10'06'00'06'31'20'01,
    0x00'10'06'00'06'32'20'01,
    0x00'10'06'00'06'61'08'01,
    0x00'10'06'00'06'61'20'01,
    0x00'10'06'00'06'71'08'01,
    0x00'10'06'00'06'71'20'01,
    0x00'10'06'00'06'81'08'01,
    0x00'10'06'00'06'81'20'01,
    0x00'10'06'00'07'18'01'01,
    0x00'10'06'00'07'61'02'01, // 5
    0x00'10'06'00'07'61'08'01,
    0x00'10'06'00'07'61'20'01,
    0x00'10'06'00'07'71'02'01, // 5
    0x00'10'06'00'07'71'03'01,
    0x00'10'06'05'00'16'02'01, // 5
    0x00'10'06'05'00'17'02'01, // 5
    0x00'10'06'05'00'31'03'01, // 5
    0x00'10'06'05'00'32'03'01, // 5
    0x00'10'06'05'00'41'03'01, // 5
    0x00'10'06'05'00'41'04'01, // 5
    0x00'10'06'05'00'42'03'01, // 5
    0x00'10'06'05'00'61'03'01, // 5
    0x00'10'06'05'05'13'03'01,
    0x00'10'06'05'06'41'20'01,
    0x00'10'06'06'00'17'02'01, // 5
    0x00'10'06'06'00'41'03'01, // 5
    0x00'10'06'06'00'51'03'01, // 5
    0x00'10'06'06'00'71'03'01, // 5
    0x00'10'06'07'00'11'01'01,
    0x00'10'06'07'00'15'02'01, // 5
    0x00'10'06'07'00'16'02'01, // 5
    0x00'10'06'07'00'32'03'01, // 5
    0x00'10'06'07'00'42'03'01, // 5
    0x00'10'06'07'00'51'03'01, // 5
    0x00'10'06'07'00'61'03'01, // 5
    0x00'10'06'07'00'71'03'01, // 5
    0x00'10'06'07'00'81'03'01, // 5
    0x00'10'06'0f'00'61'03'01, // 5
    0x00'10'07'00'00'13'03'01, // 5
    0x00'10'07'00'00'13'04'01, // 5
    0x00'10'07'00'00'14'03'01, // 5
    0x00'10'07'00'00'14'04'01, // 5
    0x00'10'07'00'00'15'04'01, // 5
    0x00'10'07'00'00'16'03'01, // 5
    0x00'10'07'00'00'17'04'01, // 5
    0x00'10'07'00'00'18'03'01, // 5
    0x00'10'07'00'00'18'04'01, // 5
    0x00'10'07'00'00'21'04'01, // 5
    0x00'10'07'00'00'31'08'01,
    0x00'10'07'00'00'31'20'01,
    0x00'10'07'00'00'32'03'01, // 5
    0x00'10'07'00'00'32'20'01,
    0x00'10'07'00'00'41'03'01, // 5
    0x00'10'07'00'00'41'08'01, // 5
    0x00'10'07'00'00'41'20'01, // 5
    0x00'10'07'00'00'42'03'01, // 5
    0x00'10'07'00'00'42'05'01, // 5
    0x00'10'07'00'00'42'08'01, // 5
    0x00'10'07'00'00'42'20'01, // 5
    0x00'10'07'00'00'51'03'01, // 5
    0x00'10'07'00'00'51'08'01, // 5
    0x00'10'07'00'00'51'20'01, // 5
    0x00'10'07'00'00'61'03'01, // 5
    0x00'10'07'00'00'61'08'01, // 5
    0x00'10'07'00'00'61'20'01, // 5
    0x00'10'07'00'00'71'03'01, // 5
    0x00'10'07'00'00'71'08'01, // 5
    0x00'10'07'00'00'71'20'01, // 5
    0x00'10'07'00'00'81'03'01, // 5
    0x00'10'07'00'00'81'08'01, // 5
    0x00'10'07'00'00'81'20'01, // 5
    0x00'10'07'00'05'13'04'01, // 5
    0x00'10'07'00'05'21'04'01, // 5
    0x00'10'07'00'05'32'20'01,
    0x00'10'07'00'05'41'05'01, // 5
    0x00'10'07'00'05'41'08'01,
    0x00'10'07'00'06'21'02'01, // 5
    0x00'10'07'00'06'21'03'01,
    0x00'10'07'00'06'31'08'01,
    0x00'10'07'00'06'31'20'01,
    0x00'10'07'00'06'32'20'01,
    0x00'10'07'00'06'41'20'01,
    0x00'10'07'00'06'51'08'01,
    0x00'10'07'00'06'51'20'01,
    0x00'10'07'00'06'71'08'01,
    0x00'10'07'00'07'18'01'01,
    0x00'10'07'00'07'21'01'01, // 5
    0x00'10'07'00'07'21'03'01,
    0x00'10'07'00'07'21'04'01, // 5
    0x00'10'07'00'07'31'04'01, // 5
    0x00'10'07'00'07'31'08'01,
    0x00'10'07'00'07'32'20'01,
    0x00'10'07'00'07'41'05'01, // 5
    0x00'10'07'00'07'41'08'01,
    0x00'10'07'00'07'41'20'01, // 5
    0x00'10'07'00'07'51'08'01,
    0x00'10'07'00'07'61'03'01,
    0x00'10'07'00'07'61'08'01,
    0x00'10'07'00'07'71'01'01,
    0x00'10'07'00'07'71'02'01, // 5
    0x00'10'07'00'07'71'03'01,
    0x00'10'07'00'07'71'08'01,
    0x00'10'07'00'07'71'20'01,
    0x00'10'07'00'07'81'01'01,
    0x00'10'07'00'07'81'02'01, // 5
    0x00'10'07'00'07'81'03'01,
    0x00'10'07'00'07'81'08'01,
    0x00'10'07'00'07'81'20'01,
    0x00'10'07'00'0f'42'03'01, // 1
    0x00'10'07'05'00'13'03'01, // 5
    0x00'10'07'05'00'14'04'01, // 5
    0x00'10'07'05'00'15'03'01, // 5
    0x00'10'07'05'00'15'04'01, // 5
    0x00'10'07'05'00'16'03'01, // 5
    0x00'10'07'05'00'16'04'01, // 5
    0x00'10'07'05'00'17'03'01, // 5
    0x00'10'07'05'00'17'04'01, // 5
    0x00'10'07'05'00'18'03'01, // 5
    0x00'10'07'05'00'18'03'21, // 5
    0x00'10'07'05'00'18'04'01, // 5
    0x00'10'07'05'00'23'03'01, // 5
    0x00'10'07'05'00'23'04'01, // 5
    0x00'10'07'05'00'24'03'01, // 5
    0x00'10'07'05'00'24'04'01, // 5
    0x00'10'07'05'00'32'03'01, // 5
    0x00'10'07'05'00'42'03'01, // 5
    0x00'10'07'05'00'42'04'01, // 5
    0x00'10'07'05'00'51'03'01, // 5
    0x00'10'07'05'00'71'03'01, // 5
    0x00'10'07'06'00'71'03'01, // 5
    0x00'10'07'06'00'81'03'01, // 5
    0x00'10'07'07'00'13'03'01, // 5
    0x00'10'07'07'00'13'04'01, // 5
    0x00'10'07'07'00'14'03'01, // 5
    0x00'10'07'07'00'14'04'01, // 5
    0x00'10'07'07'00'15'03'01, // 5
    0x00'10'07'07'00'15'04'01, // 5
    0x00'10'07'07'00'16'03'01, // 5
    0x00'10'07'07'00'16'04'01, // 5
    0x00'10'07'07'00'17'03'01, // 5
    0x00'10'07'07'00'17'04'01, // 5
    0x00'10'07'07'00'18'03'01, // 5
    0x00'10'07'07'00'18'04'01, // 5
    0x00'10'07'07'00'23'03'01, // 5
    0x00'10'07'07'00'23'04'01, // 5
    0x00'10'07'07'00'24'03'01, // 5
    0x00'10'07'07'00'24'04'01, // 5
    0x00'10'07'07'00'31'03'01, // 5
    0x00'10'07'07'00'32'03'01, // 5
    0x00'10'07'07'00'32'04'01, // 5
    0x00'10'07'07'00'42'03'01, // 5
    0x00'10'07'07'00'51'03'01, // 5
    0x00'10'07'07'00'61'03'01, // 5
    0x00'10'07'07'00'71'03'01, // 5
    0x00'10'07'07'00'81'03'01, // 5
    0x00'10'07'07'06'32'04'01, // 5
    0x00'10'07'07'06'61'03'01, // 5
    0x00'10'0f'00'0f'21'08'01, // 5
    0x00'10'0f'07'00'32'03'01, // 5
    0x00'10'0f'0f'00'16'03'01, // 5
    0x00'11'00'00'00'12'02'01, // 5
    0x00'11'00'00'00'12'03'01,
    0x00'11'00'00'00'12'04'01, // 5
    0x00'11'00'00'00'12'08'01, // 5
    0x00'11'00'00'00'12'08'21, // 5
    0x00'11'00'00'00'13'08'01, // 5
    0x00'11'00'00'00'14'05'01, // 5
    0x00'11'00'00'00'21'02'01, // 5
    0x00'11'00'00'00'41'08'01,
    0x00'11'00'00'00'41'20'01,
    0x00'11'00'00'01'12'02'01, // 5
    0x00'11'00'00'01'14'08'01, // 1
    0x00'11'00'00'05'12'01'01, // 5
    0x00'11'00'00'05'14'08'01,
    0x00'11'00'00'05'22'01'01, // 5
    0x00'11'00'00'05'22'05'01, // 5
    0x00'11'00'00'05'22'0f'01, // 5
    0x00'11'00'00'05'22'20'01, // 5
    0x00'11'00'00'06'12'02'01, // 5
    0x00'11'00'00'06'21'05'01, // 5
    0x00'11'00'00'06'21'08'01,
    0x00'11'00'00'06'21'0f'01, // 5
    0x00'11'00'00'06'21'20'01, // 5
    0x00'11'00'00'06'22'08'01,
    0x00'11'00'00'06'22'08'21, // 5
    0x00'11'00'00'06'22'20'01,
    0x00'11'00'00'06'31'02'01, // 5
    0x00'11'00'00'06'31'03'01,
    0x00'11'00'00'06'31'04'01, // 5
    0x00'11'00'00'06'31'05'01, // 5
    0x00'11'00'00'06'31'07'01, // 5
    0x00'11'00'00'06'31'08'01,
    0x00'11'00'00'06'31'20'01,
    0x00'11'00'00'07'12'02'01, // 5
    0x00'11'00'00'07'13'08'11,
    0x00'11'00'00'07'14'02'01, // 5
    0x00'11'00'00'07'14'08'01,
    0x00'11'00'00'07'21'05'01, // 5
    0x00'11'00'00'07'21'08'01,
    0x00'11'00'00'07'21'0f'01, // 5
    0x00'11'00'00'07'22'01'01,
    0x00'11'00'00'07'22'01'21, // 5
    0x00'11'00'00'07'22'08'01,
    0x00'11'00'00'07'22'20'01, // 5
    0x00'11'00'00'07'31'01'01, // 5
    0x00'11'00'00'07'31'02'01, // 5
    0x00'11'00'00'07'41'02'01, // 5
    0x00'11'00'00'07'41'08'01,
    0x00'11'00'00'07'41'20'01,
    0x00'11'00'05'00'12'02'01, // 5
    0x00'11'00'05'00'12'03'01,
    0x00'11'00'05'00'13'05'01, // 5
    0x00'11'00'05'00'14'20'01,
    0x00'11'00'05'00'31'02'01, // 5
    0x00'11'00'05'01'14'20'01, // 5
    0x00'11'00'05'05'12'01'01, // 5
    0x00'11'00'05'05'13'08'01,
    0x00'11'00'05'05'14'08'01,
    0x00'11'00'05'05'14'20'01,
    0x00'11'00'05'05'21'01'01, // 5
    0x00'11'00'05'05'41'01'01, // 5
    0x00'11'00'05'06'12'08'21, // 1
    0x00'11'00'05'06'14'05'01, // 5
    0x00'11'00'05'06'14'08'01,
    0x00'11'00'05'06'14'20'01,
    0x00'11'00'05'06'22'01'41,
    0x00'11'00'05'06'41'03'01,
    0x00'11'00'05'07'12'02'01, // 5
    0x00'11'00'05'07'13'03'01,
    0x00'11'00'05'07'13'04'01, // 5
    0x00'11'00'05'07'14'02'01, // 5
    0x00'11'00'05'07'14'08'01,
    0x00'11'00'05'07'14'20'01,
    0x00'11'00'05'07'21'01'01, // 5
    0x00'11'00'05'07'41'01'01,
    0x00'11'00'06'00'12'03'01, // 5
    0x00'11'00'06'00'12'04'01, // 5
    0x00'11'00'06'00'21'03'11,
    0x00'11'00'06'00'21'08'01,
    0x00'11'00'06'00'21'0f'01, // 5
    0x00'11'00'06'00'21'20'01,
    0x00'11'00'06'01'12'02'01, // 5
    0x00'11'00'06'01'12'04'01, // 5
    0x00'11'00'06'01'12'05'01, // 5
    0x00'11'00'06'01'12'20'01, // 5
    0x00'11'00'06'01'21'0f'01, // 5
    0x00'11'00'06'05'12'01'01, // 5
    0x00'11'00'06'05'12'03'01, // 5
    0x00'11'00'06'05'12'04'01, // 5
    0x00'11'00'06'05'12'05'01, // 5
    0x00'11'00'06'05'21'01'01, // 5
    0x00'11'00'06'05'21'08'01,
    0x00'11'00'06'05'21'0f'01, // 5
    0x00'11'00'06'05'21'20'01,
    0x00'11'00'06'06'12'04'01, // 5
    0x00'11'00'06'06'12'05'01, // 5
    0x00'11'00'06'06'13'03'01, // 5
    0x00'11'00'06'06'13'05'01, // 5
    0x00'11'00'06'06'21'08'01,
    0x00'11'00'06'06'21'0f'01, // 5
    0x00'11'00'06'06'21'20'01,
    0x00'11'00'06'07'12'02'01, // 5
    0x00'11'00'06'07'12'03'01, // 5
    0x00'11'00'06'07'12'04'01, // 5
    0x00'11'00'06'07'12'05'01, // 5
    0x00'11'00'06'07'21'01'01, // 5
    0x00'11'00'06'07'21'08'01,
    0x00'11'00'06'07'21'0f'01, // 5
    0x00'11'00'06'07'21'20'01,
    0x00'11'00'06'0f'41'01'01, // 1
    0x00'11'00'07'00'11'01'51,
    0x00'11'00'07'00'13'05'01, // 5
    0x00'11'00'07'00'13'08'01,
    0x00'11'00'07'00'13'08'11,
    0x00'11'00'07'00'13'20'01,
    0x00'11'00'07'00'22'04'01, // 5
    0x00'11'00'07'01'12'05'01, // 5
    0x00'11'00'07'01'13'20'01, // 5
    0x00'11'00'07'01'14'02'01, // 5
    0x00'11'00'07'05'12'01'01, // 5
    0x00'11'00'07'05'12'05'01, // 5
    0x00'11'00'07'05'13'03'01, // 5
    0x00'11'00'07'05'13'08'01,
    0x00'11'00'07'05'13'20'01,
    0x00'11'00'07'05'14'02'01, // 5
    0x00'11'00'07'05'14'03'01, // 5
    0x00'11'00'07'05'14'08'01,
    0x00'11'00'07'05'21'01'01, // 5
    0x00'11'00'07'05'22'08'01, // 5
    0x00'11'00'07'05'22'20'01, // 5
    0x00'11'00'07'05'31'01'01,
    0x00'11'00'07'06'12'01'01, // 5
    0x00'11'00'07'06'13'08'01,
    0x00'11'00'07'06'13'20'01,
    0x00'11'00'07'06'22'01'01,
    0x00'11'00'07'06'31'02'01, // 5
    0x00'11'00'07'07'12'08'01,
    0x00'11'00'07'07'13'01'01, // 5
    0x00'11'00'07'07'13'03'01, // 5
    0x00'11'00'07'07'13'04'01, // 5
    0x00'11'00'07'07'13'20'01,
    0x00'11'00'07'07'14'02'01, // 5
    0x00'11'00'07'07'21'01'01, // 5
    0x00'11'00'07'07'22'01'01,
    0x00'11'00'07'07'22'02'01, // 5
    0x00'11'00'07'07'31'01'01,
    0x00'11'00'0f'00'22'08'01, // 5
    0x00'11'01'01'05'21'01'01, // 5
    0x00'11'01'01'07'21'01'01, // 5
    0x00'11'01'02'02'14'03'01, // 2
    0x00'11'05'00'00'11'01'51,
    0x00'11'05'00'00'21'02'01, // 5
    0x00'11'05'00'00'41'05'01, // 5
    0x00'11'05'00'00'41'08'01,
    0x00'11'05'00'00'41'20'01,
    0x00'11'05'00'05'31'08'01,
    0x00'11'05'00'05'41'08'01,
    0x00'11'05'00'05'41'20'01,
    0x00'11'05'00'06'14'02'01, // 5
    0x00'11'05'00'06'14'08'01,
    0x00'11'05'00'06'21'20'01, // 5
    0x00'11'05'00'06'31'08'01,
    0x00'11'05'00'06'41'08'01,
    0x00'11'05'00'06'41'20'01,
    0x00'11'05'00'07'21'05'01, // 5
    0x00'11'05'00'07'21'08'01,
    0x00'11'05'00'07'21'0f'01, // 5
    0x00'11'05'00'07'31'01'01,
    0x00'11'05'00'07'31'03'01,
    0x00'11'05'00'07'31'08'01,
    0x00'11'05'00'07'41'01'01,
    0x00'11'05'00'07'41'02'01, // 5
    0x00'11'05'00'07'41'03'01,
    0x00'11'05'00'07'41'08'01,
    0x00'11'05'00'07'41'20'01,
    0x00'11'05'05'00'22'01'01, // 5
    0x00'11'05'05'00'31'02'01, // 5
    0x00'11'05'05'05'21'01'01, // 5
    0x00'11'05'05'06'14'03'01,
    0x00'11'05'05'07'21'01'01, // 5
    0x00'11'05'06'00'31'07'01, // 5
    0x00'11'05'06'00'31'08'01,
    0x00'11'05'06'00'31'20'01,
    0x00'11'05'06'00'41'02'01, // 5
    0x00'11'05'06'01'31'07'01, // 5
    0x00'11'05'06'05'21'01'01, // 5
    0x00'11'05'06'05'31'02'01, // 5
    0x00'11'05'06'05'31'07'01, // 5
    0x00'11'05'06'05'31'08'01,
    0x00'11'05'06'05'31'20'01,
    0x00'11'05'06'06'13'03'01, // 5
    0x00'11'05'06'06'13'05'01, // 5
    0x00'11'05'06'06'14'03'01,
    0x00'11'05'06'06'31'05'01, // 5
    0x00'11'05'06'06'31'07'01, // 5
    0x00'11'05'06'06'31'08'01,
    0x00'11'05'06'06'31'20'01,
    0x00'11'05'06'07'21'01'01, // 5
    0x00'11'05'06'07'21'01'21, // 5
    0x00'11'05'06'07'31'07'01, // 5
    0x00'11'05'06'07'31'08'01,
    0x00'11'05'06'07'31'20'01,
    0x00'11'05'07'00'41'02'01, // 5
    0x00'11'05'07'05'21'01'01, // 5
    0x00'11'05'07'05'31'02'01, // 5
    0x00'11'05'07'07'21'01'01, // 5
    0x00'11'05'0f'07'21'01'01, // 5
    0x00'11'06'00'00'31'03'01, // 5
    0x00'11'06'00'06'21'03'01,
    0x00'11'06'00'06'21'04'01, // 5
    0x00'11'06'00'06'21'05'01, // 5
    0x00'11'06'00'06'21'08'01,
    0x00'11'06'00'06'21'20'01,
    0x00'11'06'00'06'31'08'01,
    0x00'11'06'00'06'31'20'01,
    0x00'11'06'00'07'13'01'01,
    0x00'11'06'00'07'41'02'01, // 5
    0x00'11'06'00'07'41'04'01, // 5
    0x00'11'06'00'07'41'20'01,
    0x00'11'06'05'05'21'01'01, // 5
    0x00'11'06'05'06'12'03'41,
    0x00'11'06'05'06'13'02'01, // 5
    0x00'11'06'05'07'21'01'01, // 5
    0x00'11'06'06'05'13'01'01, // 5
    0x00'11'06'06'05'21'01'01, // 5
    0x00'11'06'06'07'21'01'01, // 5
    0x00'11'06'07'00'11'01'01,
    0x00'11'06'07'05'21'01'01, // 5
    0x00'11'06'07'07'21'01'01, // 5
    0x00'11'06'0f'05'21'01'01, // 5
    0x00'11'07'00'00'21'03'01,
    0x00'11'07'00'00'21'04'01, // 5
    0x00'11'07'00'00'21'05'01, // 5
    0x00'11'07'00'00'21'0f'01, // 5
    0x00'11'07'00'00'21'20'01,
    0x00'11'07'00'00'31'05'01, // 5
    0x00'11'07'00'00'31'07'01, // 5
    0x00'11'07'00'00'31'08'01,
    0x00'11'07'00'00'31'20'01,
    0x00'11'07'00'00'41'08'01,
    0x00'11'07'00'00'41'20'01,
    0x00'11'07'00'01'21'0f'01, // 5
    0x00'11'07'00'05'12'01'01, // 5
    0x00'11'07'00'05'21'04'01, // 5
    0x00'11'07'00'05'21'08'01,
    0x00'11'07'00'05'21'0f'01, // 5
    0x00'11'07'00'05'21'20'01,
    0x00'11'07'00'05'41'05'01, // 5
    0x00'11'07'00'05'41'08'01,
    0x00'11'07'00'05'41'20'01,
    0x00'11'07'00'06'21'02'01, // 5
    0x00'11'07'00'06'21'03'01,
    0x00'11'07'00'06'21'04'01, // 5
    0x00'11'07'00'06'21'05'01, // 5
    0x00'11'07'00'06'21'08'01,
    0x00'11'07'00'06'21'0f'01, // 5
    0x00'11'07'00'06'21'20'01,
    0x00'11'07'00'06'31'08'01,
    0x00'11'07'00'06'41'08'01,
    0x00'11'07'00'06'41'20'01,
    0x00'11'07'00'07'13'01'01,
    0x00'11'07'00'07'21'01'01, // 5
    0x00'11'07'00'07'21'02'01, // 5
    0x00'11'07'00'07'21'03'01,
    0x00'11'07'00'07'21'04'01, // 5
    0x00'11'07'00'07'21'08'01,
    0x00'11'07'00'07'21'0f'01, // 5
    0x00'11'07'00'07'21'20'01,
    0x00'11'07'00'07'31'02'01, // 5
    0x00'11'07'00'07'31'05'01, // 5
    0x00'11'07'00'07'31'07'01, // 5
    0x00'11'07'00'07'31'08'01,
    0x00'11'07'00'07'31'20'01,
    0x00'11'07'00'07'41'08'01,
    0x00'11'07'00'07'41'20'01,
    0x00'11'07'00'0f'21'08'01, // 1
    0x00'11'07'05'00'13'02'01, // 5
    0x00'11'07'05'00'13'03'01, // 5
    0x00'11'07'05'00'14'02'01, // 5
    0x00'11'07'05'00'31'02'01, // 5
    0x00'11'07'05'05'12'01'01, // 5
    0x00'11'07'05'05'21'01'01, // 5
    0x00'11'07'05'07'21'01'01, // 5
    0x00'11'07'06'00'13'02'01, // 5
    0x00'11'07'06'00'14'02'01, // 5
    0x00'11'07'06'05'21'01'01, // 5
    0x00'11'07'06'06'21'08'31, // 1
    0x00'11'07'06'06'22'03'41,
    0x00'11'07'06'07'21'01'01, // 5
    0x00'11'07'07'00'13'02'01, // 5
    0x00'11'07'07'00'41'02'01, // 5
    0x00'11'07'07'05'21'01'01, // 5
    0x00'11'07'07'07'21'01'01, // 5
    0x00'11'07'0f'05'21'01'01, // 5
    0x01'01'06'05'00'21'08'01, // 5
    0x01'10'00'07'07'15'01'01,
    0x01'10'05'06'00'23'08'01, // 5
    0x01'10'05'06'06'17'08'01,
    0x01'10'06'07'00'13'03'01,
    0x01'10'07'05'00'15'01'01,
    0x01'11'00'00'07'13'03'01, // 5
    0x01'11'00'06'00'13'03'01, // 5
    0x01'11'00'07'05'12'08'01,
    0x01'11'00'07'07'21'01'01, // 5
    0x01'11'05'06'06'14'08'01,
    0x01'11'07'00'00'21'08'01,
    0x01'11'07'00'07'21'08'01,
    0x01'11'07'06'00'21'01'01,
    0x20'00'00'06'00'11'05'01, // 5
    0x20'00'00'06'05'11'05'01, // 5
    0x20'00'00'06'06'11'05'01, // 5
    0x20'00'00'06'07'11'05'01, // 5
    0x20'00'05'05'05'11'01'01, // 3
    0x20'00'05'05'05'11'04'01, // 3
    0x20'00'05'05'05'11'20'01, // 3
    0x20'00'06'00'00'11'03'01,
    0x20'00'06'06'06'11'01'01, // 3
    0x20'00'06'06'06'11'04'01, // 3
    0x20'00'06'06'06'11'20'01, // 3
    0x20'01'00'06'00'11'05'01, // 5
    0x20'01'00'06'01'11'05'01, // 5
    0x20'01'00'06'05'11'05'01, // 5
    0x20'01'00'06'06'11'05'01, // 5
    0x20'01'00'06'07'11'05'01, // 5
    0x20'01'06'00'00'11'03'01,
    0x20'10'00'06'00'13'08'01,
    0x20'10'00'06'00'15'01'11, // 5
    0x20'10'00'06'00'15'03'01, // 5
    0x20'10'00'06'00'15'04'01, // 5
    0x20'10'00'06'00'15'08'01, // 5
    0x20'10'00'06'00'15'20'01, // 5
    0x20'10'00'06'00'16'03'01, // 5
    0x20'10'00'06'00'16'04'01, // 5
    0x20'10'00'06'00'16'08'01, // 5
    0x20'10'00'06'00'16'20'01, // 5
    0x20'10'00'06'00'17'03'01, // 5
    0x20'10'00'06'00'17'04'01, // 5
    0x20'10'00'06'00'17'08'01, // 5
    0x20'10'00'06'00'17'20'01, // 5
    0x20'10'00'06'00'18'03'01, // 5
    0x20'10'00'06'00'18'08'21, // 5
    0x20'10'00'06'00'24'04'01, // 5
    0x20'10'00'06'00'24'20'01, // 5
    0x20'10'00'06'05'23'01'01,
    0x20'10'00'06'05'23'02'01, // 5
    0x20'10'00'06'05'23'03'01,
    0x20'10'00'06'05'23'04'01, // 5
    0x20'10'00'06'05'23'05'01, // 5
    0x20'10'00'06'05'24'01'01,
    0x20'10'00'06'06'14'04'01, // 5
    0x20'10'00'06'06'14'05'01, // 5
    0x20'10'00'06'07'16'03'01, // 5
    0x20'10'00'06'07'16'04'01, // 5
    0x20'10'00'06'07'16'05'01, // 5
    0x20'10'00'06'07'16'08'01, // 5
    0x20'10'00'06'07'16'20'01, // 5
    0x20'10'00'06'07'23'01'01,
    0x20'10'00'06'07'23'02'01, // 5
    0x20'10'00'06'07'23'03'01,
    0x20'10'00'06'07'24'01'01,
    0x20'10'00'07'00'13'03'01, // 5
    0x20'10'00'07'00'13'04'01, // 5
    0x20'10'00'07'00'14'03'01, // 5
    0x20'10'00'07'00'14'08'01, // 5
    0x20'10'00'07'00'14'20'01, // 5
    0x20'10'00'07'00'15'03'01, // 5
    0x20'10'00'07'00'15'08'01, // 5
    0x20'10'00'07'00'15'08'31, // 5
    0x20'10'00'07'00'15'20'01, // 5
    0x20'10'00'07'00'16'03'01, // 5
    0x20'10'00'07'00'16'08'01, // 5
    0x20'10'00'07'00'16'20'01, // 5
    0x20'10'00'07'00'17'03'01, // 5
    0x20'10'00'07'00'17'08'01, // 5
    0x20'10'00'07'00'17'20'01, // 5
    0x20'10'00'07'00'23'01'21, // 5
    0x20'10'00'07'00'24'03'01, // 5
    0x20'10'00'07'00'24'08'01, // 5
    0x20'10'00'07'00'24'20'01, // 5
    0x20'10'00'07'07'16'03'01, // 5
    0x20'10'00'07'07'16'04'01, // 5
    0x20'10'00'07'07'16'05'01, // 5
    0x20'10'00'07'07'16'08'01, // 5
    0x20'10'00'07'07'16'20'01, // 5
    0x20'10'00'07'0f'16'08'01, // 5
    0x20'10'01'01'00'11'01'01, // 4
    0x20'10'01'01'06'12'01'01, // 5
    0x20'10'01'01'06'21'01'01, // 5
    0x20'10'01'02'00'11'01'01, // 4
    0x20'10'02'01'00'11'01'01, // 4
    0x20'10'02'02'00'11'01'01, // 5
    0x20'10'05'05'06'21'01'01, // 5
    0x20'10'05'05'06'32'01'11, // 5
    0x20'10'05'07'05'11'01'41, // 5
    0x20'10'05'07'05'21'01'01, // 5
    0x20'10'06'00'06'51'03'51, // 5
    0x20'10'06'06'06'42'04'01, // 5
    0x20'10'06'07'00'11'01'01,
    0x20'10'07'00'06'31'02'01, // 5
    0x20'10'07'00'06'31'03'01,
    0x20'10'07'05'00'11'01'01,
    0x20'10'07'05'05'11'01'31, // 5
    0x20'10'07'06'00'11'01'01,
    0x20'10'0f'00'00'11'01'01, // 5
    0x20'11'00'00'00'21'01'21, // 5
    0x20'11'00'06'00'13'08'01,
    0x20'11'00'07'00'12'01'21, // 5
    0x20'11'00'07'00'13'03'01, // 5
    0x20'11'00'07'06'22'02'01, // 5
    0x20'11'00'07'06'22'03'01,
    0x20'11'00'07'06'22'08'01,
    0x20'11'01'01'00'11'01'01, // 4
    0x20'11'01'01'06'12'01'01, // 5
    0x20'11'01'01'06'21'01'01, // 5
    0x20'11'01'02'00'11'01'01, // 4
    0x20'11'02'01'00'11'01'01, // 4
    0x20'11'02'02'00'11'01'01, // 4
    0x20'11'05'05'00'13'01'11, // 5
    0x20'11'05'07'00'11'01'01,
    0x20'11'05'07'00'11'01'11,
    0x20'11'05'07'00'11'01'51, // 5
    0x20'11'06'00'01'12'01'01, // 5
    0x20'11'06'05'00'31'01'11, // 5
    0x20'11'07'00'01'12'01'01, // 5
    0x20'11'07'05'00'11'01'01,
    0x20'11'07'06'00'11'01'01,
    0x20'11'0e'0e'08'11'01'01, // 6
    0x20'11'0f'05'06'21'01'01, // 5
    0x20'11'1e'1e'08'11'01'01, // 6
    0x21'00'00'06'00'62'01'01,
    0x21'10'00'06'00'14'03'01,
    0x21'10'07'06'00'11'01'01,
    0x21'11'00'05'00'12'01'01, // 5
    0x21'11'00'07'00'31'01'01,
    0x21'11'05'07'00'11'01'01,
    0x21'11'07'07'00'21'01'01,
    0x30'10'00'05'00'31'01'21, // 5
    0x30'10'00'07'00'16'01'21, // 5
    0x30'10'01'01'00'11'01'01, // 4
    0x30'10'01'02'01'11'01'01, // 4
    0x30'10'01'02'02'11'01'01, // 4
    0x30'10'01'02'02'11'08'01, // 4
    0x30'10'01'02'05'11'01'01, // 4
    0x30'10'02'01'00'11'01'01, // 4
    0x30'10'05'00'00'11'01'01,
    0x30'10'06'07'00'12'01'31, // 5
    0x30'10'07'00'00'11'01'01,
    0x30'10'07'05'00'11'01'01,
    0x30'10'07'06'00'11'01'01,
    0x30'11'00'00'00'11'01'01, // 5
    0x30'11'01'01'00'11'01'01, // 4
    0x30'11'01'01'01'11'01'01, // 4
    0x30'11'01'02'05'11'01'01, // 4
    0x30'11'02'01'00'11'01'01, // 4
    0x30'11'02'01'01'11'01'01, // 4
    0x30'11'02'02'01'11'01'01, // 4
    0x30'11'05'05'07'41'01'21, // 5
    0x30'11'05'06'07'14'01'21, // 5
    0x30'11'05'07'07'14'01'21, // 5
    0x40'00'05'05'05'11'04'01, // 3
    0x40'00'05'05'05'11'20'01, // 3
    0x40'00'06'06'06'11'04'01, // 3
    0x40'00'06'06'06'11'20'01, // 3
    0x40'10'02'01'00'11'01'01, // 4
    0x40'10'07'00'00'21'01'21, // 5
};
// clang-format on
constexpr std::uint32_t matmul_grid_main_count = sizeof(matmul_grid_main_cells) / sizeof(matmul_grid_main_cells[0]);

// the table is sorted and free of duplicates, as the bisection below needs
constexpr bool matmul_grid_main_sorted()
{
    for (std::uint32_t i = 1; i < matmul_grid_main_count; i++)
    {
        if (matmul_grid_main_cells[i - 1] >= matmul_grid_main_cells[i])
        {
            return false;
        }
    }
    return true;
}
static_assert(matmul_grid_main_sorted(), "matmul_grid_main_cells must be strictly increasing");

// every cell is a block that fits the DEST of its sync mode and accumulate width: 16 fp16 tiles, half of them at half sync, half again at 32-bit DEST
constexpr bool matmul_grid_main_fits_dest()
{
    for (std::uint32_t i = 0; i < matmul_grid_main_count; i++)
    {
        const std::uint64_t c        = matmul_grid_main_cells[i];
        const std::uint32_t capacity = matmul_dest_tiles_fp16 >> (((c >> 52) & 1) + ((c >> 48) & 1));
        if (((c >> 20) & 0xf) * ((c >> 16) & 0xf) > capacity)
        {
            return false;
        }
    }
    return true;
}

static_assert(matmul_grid_main_fits_dest(), "a matmul_grid_main_cells block must fit the DEST of its sync mode and accumulate width");

constexpr bool matmul_grid_main_has(const std::uint64_t key)
{
    std::uint32_t lo = 0;
    std::uint32_t hi = matmul_grid_main_count;
    while (lo < hi)
    {
        const std::uint32_t mid = (lo + hi) / 2;
        if (matmul_grid_main_cells[mid] < key)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo < matmul_grid_main_count && matmul_grid_main_cells[lo] == key;
}

constexpr bool matmul_reinit_main_block(const MathFidelity fidelity, const bool half_sync, const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle,
                                        const bool l1_acc, const std::uint32_t nb)
{
    return !half_sync && throttle == 0 && !l1_acc && nb == 1 && kt == 1 && rt * ct == 2 && (fidelity == MathFidelity::LoFi || (fidelity == MathFidelity::HiFi2 && rt == 2));
}

// HiFi2 half sync blocks of two tiles and one K tile into Float16_b from Float16_b or Float32 operands: the keyed row form reads behind main's tile
// form, for every accumulate mode, transpose and block count; the tiles of fewer than 32 rows read behind
constexpr bool matmul_half_two_tile_main_block(const MathFidelity fidelity, const bool half_sync, const DataFormat in1, const DataFormat in0, const DataFormat out, const std::uint32_t rt,
                                               const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle)
{
    const auto wide = [](const DataFormat f) { return f == DataFormat::Float16_b || f == DataFormat::Float32; };
    return fidelity == MathFidelity::HiFi2 && half_sync && throttle == 0 && kt == 1 && rt * ct == 2 && out == DataFormat::Float16_b && wide(in1) && wide(in0);
}

// The key of a block in the grid cell tables (layout above matmul_grid_main_cells); all ones for a block with a field that does not fit its digits, which is in
// no cell.
constexpr std::uint64_t matmul_grid_main_key(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_acc,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle,
    const bool l1_acc,
    const std::uint32_t nb)
{
    if (!matmul_cell_digits(static_cast<std::uint32_t>(fidelity), 1) || !matmul_cell_digits(rt, 1) || !matmul_cell_digits(ct, 1) ||
        !matmul_cell_digits(kt, 2) || !matmul_cell_digits(throttle, 1) || !matmul_cell_digits(nb, 1))
    {
        return ~std::uint64_t(0);
    }
    return std::uint64_t(fidelity) << 60 | std::uint64_t(l1_acc) << 56 | std::uint64_t(half_sync) << 52 | std::uint64_t(fp32_acc) << 48 |
           std::uint64_t(in1) << 40 | std::uint64_t(in0) << 32 | std::uint64_t(out) << 24 | std::uint64_t(rt) << 20 | std::uint64_t(ct) << 16 |
           std::uint64_t(kt) << 8 | std::uint64_t(throttle) << 4 | nb;
}

// The production kernels pass nb = 1 (one inner K block) and the table holds the cells of that case. The tt-llk harness also runs blocks of nb > 1; their cells
// are in tests/helpers/include/matmul_harness_forms.h (matmul_harness_grid_main_form).
constexpr bool matmul_grid_main_form(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out,
                                     const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false, const std::uint32_t nb = 1)
{
    // Blocks of two tiles at full sync the keyed row form re-initialises slower than main's tile form (a long init
    // before every call) without reading faster: LoFi is bound by the unpack and the pack, which the row form does not relieve
    if (matmul_reinit_main_block(fidelity, half_sync, rt, ct, kt, throttle, l1_acc, nb))
    {
        return true;
    }
    if (matmul_half_two_tile_main_block(fidelity, half_sync, in1, in0, out, rt, ct, kt, throttle))
    {
        return true;
    }
    return matmul_grid_main_has(matmul_grid_main_key(fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb));
}


// Half sync single K tile blocks of Float32 output from Bfp8 operands (5-bit exponent) where the half sync end fold of the HiFi phase end reads slower than main's separate phase end.
inline constexpr matmul_grid_main_cell matmul_end_fold_off_cells[] = {
    {MathFidelity::HiFi3, true, false, DataFormat::Bfp8, DataFormat::Bfp8, DataFormat::Float32, 1, 8, 1, 0, false, 1},
    {MathFidelity::HiFi3, true, false, DataFormat::Bfp8, DataFormat::Bfp8, DataFormat::Float32, 3, 1, 1, 0, false, 1},
    {MathFidelity::HiFi3, true, false, DataFormat::Bfp8, DataFormat::Bfp8, DataFormat::Float32, 8, 1, 1, 0, false, 1},
    {MathFidelity::HiFi3, true, false, DataFormat::Bfp8, DataFormat::Float16, DataFormat::Float32, 1, 8, 1, 0, false, 1},
    {MathFidelity::HiFi4, true, false, DataFormat::Bfp8, DataFormat::Bfp8, DataFormat::Float32, 1, 8, 1, 0, false, 1},
    {MathFidelity::HiFi4, true, false, DataFormat::Bfp8, DataFormat::Bfp8, DataFormat::Float32, 8, 1, 1, 0, false, 1},
    {MathFidelity::HiFi4, true, false, DataFormat::Bfp8, DataFormat::Float16, DataFormat::Float32, 1, 8, 1, 0, false, 1},
};

constexpr bool matmul_end_fold_off(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out, const std::uint32_t rt,
                                   const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false, const std::uint32_t nb = 1)
{
    for (const matmul_grid_main_cell& c : matmul_end_fold_off_cells)
    {
        if (c.fidelity == fidelity && c.half_sync == half_sync && c.fp32_acc == fp32_acc && c.in1 == in1 && c.in0 == in0 && c.out == out && c.rt == rt && c.ct == ct && c.kt == kt &&
            c.throttle == throttle && c.l1_acc == l1_acc && c.nb == nb)
        {
            return true;
        }
    }
    return false;
}

// matmul_half_end_fold for a block whose shape is known: the cells of matmul_end_fold_off_cells skip the fold.
template <MathFidelity math_fidelity, DstSync dst_sync, bool fp32_dest, std::uint32_t kt_per_section, DataFormat out_format, DataFormat in0, DataFormat in1, std::uint32_t rt_dim, std::uint32_t ct_dim,
          std::uint32_t kt_dim>
constexpr bool matmul_half_end_fold_block()
{
    return matmul_half_end_fold<math_fidelity, dst_sync, fp32_dest, kt_per_section, out_format, in0, in1>() &&
           !matmul_end_fold_off(math_fidelity, dst_sync == DstSync::SyncHalf, fp32_dest, in1, in0, out_format, rt_dim, ct_dim, kt_dim);
}

// LoFi fp32 DEST half sync blocks of a plain call that keep main's section end in a matmul kernel: the base write ahead of the drain stall
// read slower on them
struct matmul_section_end_cell
{
    DataFormat in1;
    DataFormat in0;
    DataFormat out;
    std::uint8_t rt, ct, kt;
};

inline constexpr matmul_section_end_cell matmul_main_section_end_cells[] = {
    {DataFormat::Float32, DataFormat::Float16_b, DataFormat::Float16_b, 2, 1, 2},
    {DataFormat::Float16_b, DataFormat::Float32, DataFormat::Float16_b, 4, 1, 2},
    {DataFormat::Float16_b, DataFormat::Float16_b, DataFormat::Float16_b, 2, 1, 2},
    {DataFormat::Float32, DataFormat::Float32, DataFormat::Tf32, 3, 1, 2},
    {DataFormat::Float32, DataFormat::Float32, DataFormat::Tf32, 1, 2, 2},
    {DataFormat::Float32, DataFormat::Float16_b, DataFormat::Tf32, 1, 4, 2},
};

// Blocks that unpack per row (no hoisted row invariants) where a kernel names the block (matmul_block's block keys): there the
// shorter unpack call only moves the hand-off and reads slower than main's (LoFi half sync).
inline constexpr matmul_grid_main_cell matmul_unhoist_cells[] = {
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 2, 1, 4, 0, false, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Float32, 4, 1, 4, 0, false, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Float16_b, 1, 3, 1, 0, false, 1},
};

constexpr bool matmul_unhoist_cell(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_acc,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt)
{
    for (const matmul_grid_main_cell& c : matmul_unhoist_cells)
    {
        if (c.fidelity == fidelity && c.half_sync == half_sync && c.fp32_acc == fp32_acc && c.in1 == in1 && c.in0 == in0 && c.out == out && c.rt == rt &&
            c.ct == ct && c.kt == kt)
        {
            return true;
        }
    }
    return false;
}

// HiFi2 half sync blocks with a Float32 operand and a Bfp8_b output keep main's section end at any block: there the RISC-pushed
// base write holds the post
constexpr bool matmul_main_section_end_class(
    const MathFidelity fidelity,
    const bool half_sync,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t throttle = 0,
    const bool l1_acc            = false)
{
    return fidelity == MathFidelity::HiFi2 && half_sync && out == DataFormat::Bfp8_b && (in0 == DataFormat::Float32 || in1 == DataFormat::Float32) &&
           throttle == 0 && !l1_acc;
}

constexpr bool matmul_main_section_end(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_acc,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle = 0,
    const bool l1_acc            = false)
{
    if (matmul_main_section_end_class(fidelity, half_sync, in1, in0, out, throttle, l1_acc))
    {
        return true;
    }
    if (fidelity != MathFidelity::LoFi || !half_sync || !fp32_acc || throttle != 0 || l1_acc)
    {
        return false;
    }
    for (const matmul_section_end_cell& c : matmul_main_section_end_cells)
    {
        if (c.in1 == in1 && c.in0 == in0 && c.out == out && c.rt == rt && c.ct == ct && c.kt == kt)
        {
            return true;
        }
    }
    return false;
}

// Tiny tile cells (in0 height or in1 width under 32) where the keyed forms and the tiny module's extra keys read slower than main's: they keep main's unpack and math form.
struct matmul_tiny_main_cell
{
    MathFidelity fidelity;
    bool half_sync;
    bool fp32_acc;
    DataFormat in1;
    DataFormat in0;
    DataFormat out;
    std::uint8_t r0, c1, rt, ct, kt;
};

inline constexpr matmul_tiny_main_cell matmul_tiny_main_cells[] = {
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 4, 32, 1, 4, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp4_b, 4, 32, 1, 4, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 8, 32, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp4_b, 4, 32, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 4, 32, 1, 4, 1},
    {MathFidelity::HiFi2, true, false, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp4_b, 16, 32, 1, 8, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp4_b, 4, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 8, 32, 1, 4, 1},
    {MathFidelity::HiFi2, true, false, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 16, 32, 1, 8, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 4, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Float32, 8, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Float32, 4, 32, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Float32, 2, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float16_b, 2, 32, 1, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float16_b, 4, 16, 1, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float16_b, 8, 32, 1, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float16_b, 16, 16, 1, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float16_b, 32, 16, 1, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 4, 32, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 2, 16, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 8, 32, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 32, 16, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Float16_b, 2, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Float16_b, 8, 16, 2, 2, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Float16_b, 16, 16, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 8, 32, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 16, 16, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 16, 32, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp4_b, 8, 16, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp4_b, 8, 32, 2, 2, 4},
    {MathFidelity::HiFi2, true, false, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 16, 16, 1, 4, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 16, 16, 1, 4, 4},
    {MathFidelity::HiFi2, true, false, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 16, 32, 1, 4, 4},
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp4_b, 4, 16, 2, 2, 4},
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 4, 16, 1, 4, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Bfp4_b, 4, 16, 2, 2, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Float16_b, DataFormat::Bfp4_b, 4, 16, 1, 4, 1},
    {MathFidelity::LoFi, true, false, DataFormat::Float16_b, DataFormat::Bfp8_b, DataFormat::Bfp4_b, 16, 32, 1, 4, 4},
};

constexpr bool matmul_tiny_main_form(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out,
                                     const std::uint32_t r0, const std::uint32_t c1, const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt)
{
    if (fidelity == MathFidelity::HiFi2 && half_sync && r0 < matmul_tile_dim && c1 == matmul_tile_dim && kt == 1 && rt * ct == 2 &&
        out == DataFormat::Float16_b)
    {
        return true;
    }
    for (const matmul_tiny_main_cell& c : matmul_tiny_main_cells)
    {
        if (c.fidelity == fidelity && c.half_sync == half_sync && c.fp32_acc == fp32_acc && c.in1 == in1 && c.in0 == in0 && c.out == out && c.r0 == r0 && c.c1 == c1 && c.rt == rt &&
            c.ct == ct && c.kt == kt)
        {
            return true;
        }
    }
    return false;
}

// The k key a block runs its forms by: 0, main's unpack and math form (the opt-ins keep their own rules), where the block is one of the grid cells above; the
// caller's k steps per section otherwise.
template <
    MathFidelity math_fidelity,
    int sync,
    bool dest_acc,
    std::uint32_t kt_per_section,
    std::uint32_t kt_dim,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t throttle  = 0,
    bool l1_acc             = false,
    std::uint32_t nb        = 1,
    std::uint32_t in0_r_dim = matmul_tile_dim,
    std::uint32_t in1_c_dim = matmul_tile_dim>
constexpr std::uint32_t matmul_form_k()
{
    return (matmul_grid_main_form(math_fidelity, sync == 0, dest_acc, in1, in0, out_format, rt_dim, ct_dim, kt_dim, throttle, l1_acc, nb) ||
            matmul_tiny_main_form(math_fidelity, sync == 0, dest_acc, in1, in0, out_format, in0_r_dim, in1_c_dim, rt_dim, ct_dim, kt_dim))
               ? 0
               : kt_per_section;
}

// Cells that take a form of their own whatever the table says, keyed on the input format and the block shape (the table keys the output
// format, which cells of different input formats share): form 'R' is the hoisted rows form, 'h' the tile MOP with the hoisted unpack. The
// kernels key a forced cell as Bfp2 ('R'), Bfp2_b ('h') or Bfp4 ('r'), which matmul_default_form reads as that form (none is a ttnn type).
struct matmul_forced_form_cell
{
    MathFidelity fidelity;
    int sync; // 0 half, 1 full
    std::uint32_t min_k;
    std::uint32_t max_k;
    bool fp32_dest;
    DataFormat in;
    DataFormat out;
    DataFormat pack;
    std::uint32_t min_w; // block width (ct) in tiles
    std::uint32_t max_w;
    std::uint32_t min_h; // block height (rt) in tiles
    bool wide;           // width at least the height: the in1 side is reused
    char form;
    bool several = false; // only with several inner blocks
    int sections = 0;     // 0 any, 1 only a kernel of one DEST section, 2 only several sections
    std::uint32_t max_h = 0xFFFF; // block height (rt) in tiles, at most
    bool in0_only = false;        // the input format must be that of in0, not in1
};

// clang-format off
inline constexpr matmul_forced_form_cell matmul_forced_form_cells[] = {
    // LoFi, 16-bit DEST, one DEST section, a 1x8 block of a Float16_b in1 against a Float32 in0 over 8 k steps to Bfp8_b (static throttle 3): the table's form
    // reads behind main
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 8, .max_k = 8, .fp32_dest = false,
     .in = DataFormat::Float32, .out = DataFormat::Bfp8_b, .pack = DataFormat::Bfp8_b,
     .min_w = 8, .max_w = 8, .min_h = 1, .wide = true, .form = 'h', .sections = 1, .max_h = 1, .in0_only = true},
    // LoFi, 16-bit DEST, one DEST section, a 1x7 block over 8 k steps of a Bfp8 in0 under a Float16 in1 to a Bfp8 output: the opt-in row MOP reads
    // behind main at half sync and at full sync (the 1x6 and 1x8 blocks gain from it); the hoisted rows form reads ahead of main at both
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 8, .max_k = 8, .fp32_dest = false,
     .in = DataFormat::Bfp8, .out = DataFormat::Bfp8, .pack = DataFormat::Bfp8,
     .min_w = 7, .max_w = 7, .min_h = 1, .wide = true, .form = 'R', .sections = 1, .max_h = 1, .in0_only = true},
    {.fidelity = MathFidelity::LoFi, .sync = 1, .min_k = 8, .max_k = 8, .fp32_dest = false,
     .in = DataFormat::Bfp8, .out = DataFormat::Bfp8, .pack = DataFormat::Bfp8,
     .min_w = 7, .max_w = 7, .min_h = 1, .wide = true, .form = 'R', .sections = 1, .max_h = 1, .in0_only = true},
    // Float32 to Bfp8_b at LoFi, one k step, 32-bit DEST: the 2x2 block reads behind main on the per row unpack; the four tile row and
    // column blocks lose with the hoisted form
    // (one DEST section only: with 4 sections the hoisted form reads behind main on the math sweep)
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 1, .max_k = 1, .fp32_dest = true,
     .in = DataFormat::Float32, .out = DataFormat::Bfp8_b, .pack = DataFormat::Bfp8_b,
     .min_w = 2, .max_w = 0xFFFF, .min_h = 2, .wide = false, .form = 'R', .sections = 1},
    // Bfp8_b to Float32 at LoFi, two to four k steps, 16-bit DEST: the rows form reads behind main from a 4 tile width (the
    // tile form stays close to it); the 3 tile width takes the hoisted tile form; the tall blocks keep the tile form
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 2, .max_k = 4, .fp32_dest = false,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Float32, .pack = DataFormat::Float32,
     .min_w = 4, .max_w = 0xFFFF, .min_h = 1, .wide = true, .form = 'R'},
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 2, .max_k = 4, .fp32_dest = false,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Float32, .pack = DataFormat::Float32,
     .min_w = 3, .max_w = 3, .min_h = 1, .wide = true, .form = 'h'},
    // Bfp8_b to Float32 at HiFi4, one k step, 16-bit DEST: the hoisted tile form on the wide blocks (the tall blocks lose with it)
    // (one DEST section: the blocks the sweeps run)
    {.fidelity = MathFidelity::HiFi4, .sync = 0, .min_k = 1, .max_k = 1, .fp32_dest = false,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Float32, .pack = DataFormat::Float32,
     .min_w = 1, .max_w = 0xFFFF, .min_h = 1, .wide = true, .form = 'h', .sections = 1},
    // The rows form without the hoisted unpack ('r'; the kernels' own row MOP stays) where the hoisted unpack of the table's form reads slower than
    // main on the tt-llk dyn harness and the unhoisted one does not; the single core ttnn cells among them (Bfp8_b HiFi2 4x2, Float16_b HiFi2 8x1 at
    // half sync) read the same either way
    // Bfp8_b HiFi2, a 4 by 2 block over 2 to 32 k steps, at half sync
    {.fidelity = MathFidelity::HiFi2, .sync = 0, .min_k = 2, .max_k = 32, .fp32_dest = false,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Bfp8_b, .pack = DataFormat::Bfp8_b,
     .min_w = 2, .max_w = 2, .min_h = 4, .wide = false, .form = 'r', .sections = 0, .max_h = 4},
    // Bfp8_b to Float32 at HiFi2, half sync, one k step, 16-bit DEST, a single tile: the table's form reads behind main
    {.fidelity = MathFidelity::HiFi2, .sync = 0, .min_k = 1, .max_k = 1, .fp32_dest = false,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Float32, .pack = DataFormat::Float32,
     .min_w = 1, .max_w = 1, .min_h = 1, .wide = false, .form = 'r', .sections = 0, .max_h = 1, .in0_only = true},
    // Float16_b HiFi4 at half sync over 2 to 4 k steps, a single tile
    {.fidelity = MathFidelity::HiFi4, .sync = 0, .min_k = 2, .max_k = 4, .fp32_dest = false,
     .in = DataFormat::Float16_b, .out = DataFormat::Float16_b, .pack = DataFormat::Float16_b,
     .min_w = 1, .max_w = 1, .min_h = 1, .wide = false, .form = 'r', .sections = 0, .max_h = 1},
    // Float16_b HiFi2 at half sync over 2 to 4 k steps, an 8 tile column; LoFi over 32 k steps, 8x1 and 4x2 blocks
    {.fidelity = MathFidelity::HiFi2, .sync = 0, .min_k = 2, .max_k = 4, .fp32_dest = false,
     .in = DataFormat::Float16_b, .out = DataFormat::Float16_b, .pack = DataFormat::Float16_b,
     .min_w = 1, .max_w = 1, .min_h = 8, .wide = false, .form = 'r', .sections = 0, .max_h = 8},
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 32, .max_k = 32, .fp32_dest = false,
     .in = DataFormat::Float16_b, .out = DataFormat::Float16_b, .pack = DataFormat::Float16_b,
     .min_w = 1, .max_w = 1, .min_h = 8, .wide = false, .form = 'r', .sections = 0, .max_h = 8},
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 32, .max_k = 32, .fp32_dest = false,
     .in = DataFormat::Float16_b, .out = DataFormat::Float16_b, .pack = DataFormat::Float16_b,
     .min_w = 2, .max_w = 2, .min_h = 4, .wide = false, .form = 'r', .sections = 0, .max_h = 4},
    // LoFi, 16-bit DEST, one DEST section, a 2x2 block of 8 k steps with a Float16_b input to Bfp8_b: the hoisted tile form reads ahead of the
    // per-row unpack on the twins, and takes the static throttle 2 cell closer to main
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 8, .max_k = 8, .fp32_dest = false,
     .in = DataFormat::Float16_b, .out = DataFormat::Bfp8_b, .pack = DataFormat::Bfp8_b,
     .min_w = 2, .max_w = 2, .min_h = 2, .wide = true, .form = 'h', .sections = 1, .max_h = 2},
    // LoFi, 32-bit DEST, a 2x2 block of one k step of a Float32 input to Float16_b (static throttle 2): the per-row unpack reads behind main, the
    // hoisted tile form 0.08 ahead
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 1, .max_k = 1, .fp32_dest = true,
     .in = DataFormat::Float32, .out = DataFormat::Float16_b, .pack = DataFormat::Float16_b,
     .min_w = 2, .max_w = 2, .min_h = 2, .wide = true, .form = 'h', .sections = 1, .max_h = 2},
    // LoFi, 32-bit DEST, a 2x1 block of one k step against a Bfp8_b in0 to Bfp4_b: the table's hoisted rows form reads behind main at every code
    // position
    {.fidelity = MathFidelity::LoFi, .sync = 0, .min_k = 1, .max_k = 1, .fp32_dest = true,
     .in = DataFormat::Bfp8_b, .out = DataFormat::Bfp4_b, .pack = DataFormat::Bfp4_b,
     .min_w = 1, .max_w = 1, .min_h = 2, .wide = false, .form = 'h', .sections = 1, .max_h = 2, .in0_only = true},
};
// clang-format on

// Cells where the ttsync unpack init stall costs more than its loop gain (in1 = A, in0 = B, as the main rows)
struct matmul_ttsync_off_cell
{
    MathFidelity fidelity;
    DataFormat in1;
    DataFormat in0;
    DataFormat out;
    std::uint32_t ct, rt, kt;
};

inline constexpr matmul_ttsync_off_cell matmul_ttsync_off_cells[] = {
    {MathFidelity::LoFi, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 2, 1, 3},
    {MathFidelity::LoFi, DataFormat::Float32, DataFormat::Float32, DataFormat::Bfp8_b, 2, 1, 4},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 2, 2, 4},
    {MathFidelity::HiFi2, DataFormat::Bfp4_b, DataFormat::Bfp8_b, DataFormat::Float32, 1, 1, 1},
    {MathFidelity::HiFi2, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Float32, 1, 1, 1},
    // LoFi half sync Bfp8_b 1x2 block of 2 k steps: slower than the polling production block
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 2, 1, 2},
    // LoFi half sync 32-bit DEST Tf32 output 1x2 blocks of 2 k steps: slower
    {MathFidelity::LoFi, DataFormat::Float16_b, DataFormat::Float32, DataFormat::Tf32, 2, 1, 2},
    {MathFidelity::LoFi, DataFormat::Float16_b, DataFormat::Float16_b, DataFormat::Tf32, 2, 1, 2},
};

// Whether the ttsync unpack (unpack_auto_ttsync) is kept for a block: the cells where it measured no slower than the context poll; an opt-in on any other block runs the default unpack.
constexpr bool matmul_unpack_ttsync_cell(
    const MathFidelity fid,
    const bool half,
    const bool f32_acc,
    const DataFormat in_f,
    const DataFormat in_b,
    const DataFormat out_f,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt)
{
    for (const matmul_ttsync_off_cell& c : matmul_ttsync_off_cells)
    {
        if (c.fidelity == fid && c.in1 == in_f && c.in0 == in_b && c.out == out_f && c.ct == ct && c.rt == rt && c.kt == kt)
        {
            return false;
        }
    }
    const bool one   = rt == 1 && ct == 1;
    const bool hi_lo = fid == MathFidelity::HiFi2 || fid == MathFidelity::LoFi;
    bool take        = false;
    if (kt >= 5)
    {
        take = one && hi_lo;
    }
    else if (kt >= 2)
    {
        take = (one && (hi_lo || (fid == MathFidelity::HiFi3 && half)) &&
                !(fid == MathFidelity::HiFi3 && in_f == DataFormat::Float16_b && out_f == DataFormat::Float32 && !f32_acc)) ||
               (fid == MathFidelity::LoFi && half && rt <= 2 && ct <= 2);
        if (fid == MathFidelity::LoFi && rt == 1 && ct == 2 && in_f == DataFormat::Float32 && out_f == DataFormat::Float16_b)
        {
            take = false;
        }
        if (rt == 2 && ct == 2 && in_f == DataFormat::Float32)
        {
            take = false;
        }
        if (fid == MathFidelity::LoFi && rt == 2 && ct == 1 && in_f == DataFormat::Float32 && out_f == DataFormat::Float32 && !f32_acc)
        {
            take = false;
        }
    }
    else
    {
        take = one && half && hi_lo && !(in_f == DataFormat::Float32 && out_f == DataFormat::Float32 && !f32_acc) &&
               !(fid == MathFidelity::HiFi2 && in_f == DataFormat::Bfp8_b && out_f == DataFormat::Float32 && f32_acc) &&
               !(fid == MathFidelity::HiFi2 && in_f == DataFormat::Float16_b && out_f == DataFormat::Float32 && !f32_acc);
    }
    return take;
}

// A block of compile-time (rt, ct, kt) that runs the ttsync unpack in a kernel whose class rule (matmul_kernel_ttsync) polls: two or more k
// steps, its cell kept the ttsync unpack (matmul_unpack_ttsync_cell) for every format the kernel holds as the output, and it is not a main
// form cell. A
// LoFi kernel that mixes a 32-bit operand with a fast one stays on the class rule: its polling calls pick the held operand at run time.
// formats: every CB format of the kernel (255 = no CB)
template <std::size_t N>
constexpr bool matmul_kernel_ttsync_block(
    const MathFidelity fidelity,
    const bool full_sync,
    const bool fp32_dest,
    const std::uint8_t (&formats)[N],
    const DataFormat in0,
    const DataFormat in1,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle = 0,
    const bool l1_acc            = false)
{
    // a LoFi block of two rows and two columns polls: its ttsync unpack read slower than main
    if (fidelity == MathFidelity::LoFi && rt >= 2 && ct >= 2)
    {
        return false;
    }
    // one k step, and the Bfp8_b 3x1 block of two, measured slower than the polling production block
    const bool class_serves = matmul_kernel_ttsync(fidelity, full_sync, fp32_dest, formats);
    if (class_serves || rt == 0 || ct == 0 || kt < 2 || (in0 == DataFormat::Bfp8_b && in1 == DataFormat::Bfp8_b && rt == 3 && ct == 1 && kt == 2))
    {
        return false;
    }
    // a LoFi call that pairs a 32-bit operand with a fast one polls at half sync: it holds its operand by run time (matmul_api_reuse_dir
    // 3), and where that resolves to direction 0 its ttsync unpack read slower than main
    if (fidelity == MathFidelity::LoFi && !full_sync && matmul_kernel_lofi_mix(formats, throttle != 0))
    {
        return false;
    }
    if (fidelity == MathFidelity::LoFi && full_sync)
    {
        bool wide = false, fast = false;
        for (const std::uint8_t f : formats)
        {
            wide = wide || matmul_format_is_32bit(static_cast<DataFormat>(f));
            fast = fast || matmul_format_streams_fast(static_cast<DataFormat>(f), throttle != 0);
        }
        if (wide && fast)
        {
            return false;
        }
    }
    for (const std::uint8_t f : formats)
    {
        if (f == 0xff)
        {
            continue;
        }
        const DataFormat out = static_cast<DataFormat>(f);
        if (!matmul_unpack_ttsync_cell(fidelity, !full_sync, fp32_dest, in1, in0, out, rt, ct, kt) ||
            matmul_grid_main_form(fidelity, !full_sync, fp32_dest, in1, in0, out, rt, ct, kt, throttle, l1_acc))
        {
            return false;
        }
    }
    return true;
}

// kt is the k steps of the block (its kt_dim), matched against the cells' min_k and max_k; dest_sections tells one DEST section from several
template <
    MathFidelity math_fidelity,
    std::uint32_t kt,
    bool fp32_dest,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format,
    DataFormat pack_format,
    int sync,
    std::uint32_t h,
    std::uint32_t w,
    bool several_blocks         = false,
    std::uint32_t dest_sections = 1>
constexpr char matmul_forced_form()
{
    for (const matmul_forced_form_cell& c : matmul_forced_form_cells)
    {
        if (c.fidelity == math_fidelity && c.sync == sync && kt >= c.min_k && kt <= c.max_k && c.fp32_dest == fp32_dest && c.out == out_format &&
            c.pack == pack_format && (c.in == in0 || c.in == in1) && (!c.in0_only || c.in == in0) && w >= c.min_w && w <= c.max_w && h >= c.min_h &&
            h <= c.max_h && (!c.wide || w >= h) && (!c.several || several_blocks) &&
            (c.sections == 0 || (c.sections == 1 ? dest_sections == 1 : dest_sections > 1)))
        {
            return c.form;
        }
    }
    return 0;
}

// The key a kernel hands the table for a forced form
constexpr DataFormat matmul_forced_form_key(const char form)
{
    return form == 'R' ? DataFormat::Bfp2 : (form == 'h' ? DataFormat::Bfp2_b : (form == 'r' ? DataFormat::Bfp4 : DataFormat::Invalid));
}

// matmul_default_form of run-time arguments
constexpr char matmul_default_form_of(const MathFidelity fidelity, const bool full_sync, const bool fp32_dest, const std::uint32_t kt_per_section, const DataFormat out)
{
    const int fmt = out == DataFormat::Float16_b ? 0
                    : out == DataFormat::Float16 ? 1
                    : out == DataFormat::Float32 ? 2
                    : out == DataFormat::Bfp8_b  ? 3
                    : out == DataFormat::Bfp4_b  ? 4
                                                 : -1;
    if (kt_per_section == 0 || fmt < 0)
    {
        return '.';
    }
    const std::uint32_t k_class = kt_per_section == 1 ? 0 : (kt_per_section <= 4 ? 1 : 2);
    const std::uint32_t fid     = fidelity == MathFidelity::LoFi ? 0 : fidelity == MathFidelity::HiFi2 ? 1 : fidelity == MathFidelity::HiFi3 ? 2 : 3;
    return matmul_forms_table[((k_class * 4 + fid) * 2 + (full_sync ? 1 : 0)) * 2 + (fp32_dest ? 1 : 0)][fmt];
}

// The output key of a plain call whose ct and rt are run-time and kt constant, which names no output CB. kt is the call's kt_dim, the block K the
// cells below key; the forms table reads the same value as the call's k steps per DEST section.
// Every CB format of the kernel (formats: unpack_src_format) must key the same table form, so the form is the real output's; a Float32 CB
// under a 32-bit DEST packs as Tf32, which the table keeps on main's form. The output candidates are the formats other than in0's and
// in1's, or those two where no other is declared. Invalid (main's form) where the forms differ, where the shared form is main's, and on
// the classes where a block the kernel may run is, for a candidate output, a main-form cell (matmul_grid_main_form, matmul_tiny_main_form)
// or a forced-form cell (matmul_forced_form_cells), which the plain call cannot tell apart at compile time.
template <std::size_t N>
constexpr DataFormat matmul_fe_form_out(
    const MathFidelity fidelity,
    const bool full_sync,
    const bool fp32_dest,
    const std::uint32_t kt,
    const DataFormat in0,
    const DataFormat in1,
    const std::uint8_t (&formats)[N],
    const std::uint32_t throttle = 0)
{
    // measured on production minimal_matmul (ttnn device-only): LoFi blocks of 5 k steps or more into Float16_b gain; HiFi2 to HiFi4 keep
    // main's math form after the phase elision and the other classes did not gain
    if (fidelity != MathFidelity::LoFi || kt < 5 || throttle != 0)
    {
        return DataFormat::Invalid;
    }
    bool other = false;
    for (const std::uint8_t b : formats)
    {
        other = other || (b != 0xff && static_cast<DataFormat>(b) != in0 && static_cast<DataFormat>(b) != in1);
    }
    const std::uint32_t fp16_tiles = full_sync ? matmul_dest_tiles_fp16 : matmul_dest_tiles_fp16 / 2;
    const std::uint32_t max_tiles  = fp32_dest ? fp16_tiles / 2 : fp16_tiles;
    char form                     = 0;
    DataFormat out                = DataFormat::Invalid;
    for (const std::uint8_t b : formats)
    {
        const DataFormat f = static_cast<DataFormat>(b);
        if (b == 0xff)
        {
            continue;
        }
        const char g = (fp32_dest && f == DataFormat::Float32) ? '.' : matmul_default_form_of(fidelity, full_sync, fp32_dest, kt, f);
        if (g == '.' || (form != 0 && g != form))
        {
            return DataFormat::Invalid;
        }
        form = g;
        if (other && (f == in0 || f == in1))
        {
            continue;
        }
        out = f;
        for (std::uint32_t rt = 1; rt <= max_tiles; rt++)
        {
            for (std::uint32_t ct = 1; rt * ct <= max_tiles; ct++)
            {
                for (const bool l1_acc : {false, true})
                {
                    if (matmul_grid_main_form(fidelity, !full_sync, fp32_dest, in1, in0, f, rt, ct, kt, 0 /*throttle*/, l1_acc) ||
                        matmul_tiny_main_form(fidelity, !full_sync, fp32_dest, in1, in0, f, matmul_tile_dim /*r0*/, matmul_tile_dim /*c1*/, rt, ct, kt))
                    {
                        return DataFormat::Invalid;
                    }
                }
            }
        }
        for (const matmul_forced_form_cell& c : matmul_forced_form_cells)
        {
            if (c.fidelity == fidelity && c.sync == (full_sync ? 1 : 0) && kt >= c.min_k && kt <= c.max_k && c.fp32_dest == fp32_dest && c.out == f && c.pack == f &&
                (c.in == in0 || (!c.in0_only && c.in == in1)) && c.min_w * c.min_h <= max_tiles)
            {
                return DataFormat::Invalid;
            }
        }
    }
    return out == DataFormat::Float16_b ? out : DataFormat::Invalid;
}

// LoFi half sync rows of 8 tiles, one K tile, a narrow in1 into Bfp8 or Float16_b: the row MOP stretches the SrcA unpack
constexpr bool matmul_lofi_row8_row_mop_off(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_dest,
    const DataFormat in1,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle)
{
    const bool narrow_in1 = in1 == DataFormat::Bfp8 || in1 == DataFormat::Bfp8_b || in1 == DataFormat::Bfp4_b;
    const bool out_8_16   = out == DataFormat::Bfp8 || out == DataFormat::Bfp8_b || out == DataFormat::Float16_b;
    return fidelity == MathFidelity::LoFi && half_sync && !fp32_dest && throttle == 0 && kt == 1 && rt == 1 && ct == 8 && narrow_in1 && out_8_16;
}

// HiFi4 half sync 32-bit DEST single tiles over 4 K tiles of Float16_b or Bfp8_b into Float32: the row MOP's ADDR_MOD_6 write and restore
// around each call read behind the tile MOP
constexpr bool matmul_hifi4_tile_k4_row_mop_off(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_dest,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle)
{
    return fidelity == MathFidelity::HiFi4 && half_sync && fp32_dest && throttle == 0 && kt == 4 && rt == 1 && ct == 1 && out == DataFormat::Float32 &&
           in0 == in1 && (in1 == DataFormat::Float16_b || in1 == DataFormat::Bfp8_b);
}

// HiFi2 half sync 32-bit DEST blocks of one K tile into Float32 where the row MOP reads behind the tile MOP
struct matmul_row_mop_off_cell
{
    MathFidelity fidelity;
    bool half_sync;
    bool fp32_dest;
    DataFormat in1;
    DataFormat in0;
    DataFormat out;
    std::uint8_t rt, ct;
};

inline constexpr matmul_row_mop_off_cell matmul_row_mop_off_cells[] = {
    {MathFidelity::HiFi2, true, true, DataFormat::Bfp2_b, DataFormat::Float32, DataFormat::Float32, 4, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Bfp4_b, DataFormat::Bfp8_b, DataFormat::Float32, 1, 2},
    {MathFidelity::HiFi2, true, true, DataFormat::Bfp4_b, DataFormat::Float16_b, DataFormat::Float32, 1, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float16, DataFormat::Bfp8, DataFormat::Float32, 1, 4},
    {MathFidelity::HiFi2, true, true, DataFormat::Float16, DataFormat::Float16, DataFormat::Float32, 1, 4},
};

// The blocks that keep the tile MOP of their keyed form though the caller opts into the row MOP
constexpr bool matmul_row_mop_off(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_dest,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle)
{
    if (matmul_lofi_row8_row_mop_off(fidelity, half_sync, fp32_dest, in1, out, rt, ct, kt, throttle) ||
        matmul_hifi4_tile_k4_row_mop_off(fidelity, half_sync, fp32_dest, in1, in0, out, rt, ct, kt, throttle))
    {
        return true;
    }
    if (throttle != 0 || kt != 1)
    {
        return false;
    }
    for (const matmul_row_mop_off_cell& c : matmul_row_mop_off_cells)
    {
        if (c.fidelity == fidelity && c.half_sync == half_sync && c.fp32_dest == fp32_dest && c.in1 == in1 && c.in0 == in0 && c.out == out && c.rt == rt &&
            c.ct == ct)
        {
            return true;
        }
    }
    return false;
}

// The forced form that replaces the row MOP a caller opts into (the row_mop argument of the math calls), as the harness runs it: 0 where the row MOP stays. At half sync every
// forced cell takes the place of the row MOP, at full sync the hoisted forms ('R', 'h'). h, w and kt_dim are the caller's block keys (rt, ct and k steps of the block).
template <MathFidelity math_fidelity, bool fp32_dest, DataFormat in0, DataFormat in1, DataFormat out_format, int sync, std::uint32_t h, std::uint32_t w, std::uint32_t kt_dim, std::uint32_t kt_per_section = 0>
constexpr char matmul_row_mop_form()
{
    constexpr std::uint32_t sections = (kt_per_section == 0 || kt_per_section >= kt_dim) ? 1 : 2;
    constexpr char form =
        matmul_forced_form<math_fidelity, kt_dim, fp32_dest, in0, in1, out_format, out_format, sync, h, w, false /*several_blocks*/, sections>();
    return (form != 0 && (sync == 0 || form == 'R' || form == 'h')) ? form : 0;
}

/**
 * @brief The math fidelity whose phases cover every nonzero mantissa slice of the two matmul operands.
 *
 * A phase multiplies one slice of each operand: SrcA hi {1, m[9:6]} or lo m[5:1], SrcB hi {1, m[9:4]} or lo {m[3:0], 000}
 * of the matmul FPU. An in1 (SrcA) of Bfp4_b has 2 fraction bits, so its lo slice is zero and phase 1 adds exactly 0;
 * an in0 (SrcB) of Bfp8_b or Bfp4_b has at most 6 fraction bits, so its lo slice is zero and phase 2 adds exactly 0;
 * phase 3 needs both lo slices. Only a dropped suffix maps to an existing fidelity. Mixed operand formats keep their phases until they are keyed.
 *
 * Only equal operand formats are keyed; Invalid (unknown, the default of the compute API) keeps the requested fidelity.
 * check_out is set by the compute API, which knows the output format and DEST width; the harness keys that cell in python.
 *
 * @tparam math_fidelity: Requested math fidelity.
 * @tparam in0_format: L1 data format of in0 (unpacked to SrcB).
 * @tparam in1_format: L1 data format of in1 (unpacked to SrcA).
 */
template <
    MathFidelity math_fidelity,
    DataFormat in0_format,
    DataFormat in1_format,
    DataFormat out_format = DataFormat::Invalid,
    bool fp32_dest        = false,
    int throttle_level    = 0,
    bool check_out        = false>
constexpr MathFidelity matmul_phase_fidelity()
{
    constexpr bool lo_b_zero = in0_format == DataFormat::Bfp8_b || in0_format == DataFormat::Bfp4_b;
    // Bfp8_b x Bfp8_b at HiFi3 and HiFi4 with a 32-bit DEST or a Float32 output (or an unknown output when check_out) is pack bound and
    // measured slower with the phases dropped, so it keeps the requested fidelity
    constexpr bool keep = check_out && in0_format == DataFormat::Bfp8_b && in1_format == DataFormat::Bfp8_b && throttle_level == 0 &&
                          (math_fidelity == MathFidelity::HiFi3 || math_fidelity == MathFidelity::HiFi4) &&
                          (fp32_dest || out_format == DataFormat::Float32 || out_format == DataFormat::Invalid);
    if constexpr (in0_format != in1_format || in0_format == DataFormat::Invalid || keep)
    {
        // mixed or unknown operand formats are not folded here (the run time phase count of llk_math_matmul_phases.h drops
        // mixed pairs per operand), nor is the keep cell
        return math_fidelity;
    }
    else if constexpr (lo_b_zero)
    {
        // equal Bfp8_b or Bfp4_b operands: in0 has no lo slice, so the phases above HiFi2 add 0 (Bfp4_b in1 also drops phase 1, which
        // HiFi2 keeps as a zero add). A high fidelity request never goes below HiFi2: a workaround for a hang of a HiFi2 request of Bfp4_b x Bfp4_b in bmm
        // with reload when it ran the LoFi form (main's LoFi form completes; HiFi3 and HiFi4 without it: no result). The harness runs what production runs.
        return math_fidelity == MathFidelity::LoFi ? MathFidelity::LoFi : MathFidelity::HiFi2;
    }
    else
    {
        return math_fidelity;
    }
}
} // namespace ckernel
