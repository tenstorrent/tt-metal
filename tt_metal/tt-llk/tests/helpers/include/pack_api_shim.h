// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The compute API's pack side for tt-llk tests (JIT descriptor arrays, metal CB interface and accessors), so pack_block
// runs production's code: llk_pack_block where the tree has llk_pack_block.h, main's per-tile loop (the M arm) otherwise.
// Needs compile-time formats.

#if defined(ARCH_BLACKHOLE) && defined(LLK_TRISC_PACK)

#include <cstdint>

#include "internal/circular_buffer_interface.h"
#include "llk_pack.h"
#include "llk_pack_common.h"

#if defined(RUNTIME_FORMATS)
#error "pack_api_shim.h needs compile-time formats: the compute API's descriptor arrays are constants"
#endif

// The output CB and its tile geometry: a test sets them before the include where they differ from a 32x32 tile in CB 16.
#ifndef PACK_API_SHIM_OUT
#define PACK_API_SHIM_OUT 16
#endif
// An optional second output of the same tile geometry and its destination format, from the same DEST format.
#ifndef PACK_API_SHIM_OUT2
#define PACK_API_SHIM_OUT2 64
#endif
#ifndef PACK_API_SHIM_OUT2_FORMAT
#define PACK_API_SHIM_OUT2_FORMAT PACK_OUT
#endif
// Output B's packer input: the JIT's per-CB pack_src_format, which follows B's format (fp32 DEST); the tests pass it.
#ifndef PACK_API_SHIM_OUT2_SRC
#define PACK_API_SHIM_OUT2_SRC PACK_IN
#endif
#ifndef PACK_API_SHIM_NUM_FACES
#define PACK_API_SHIM_NUM_FACES 4
#endif
// The second output's face count, where it differs from the first's (the tile geometry otherwise follows it).
#ifndef PACK_API_SHIM_OUT2_NUM_FACES
#define PACK_API_SHIM_OUT2_NUM_FACES PACK_API_SHIM_NUM_FACES
#endif
#ifndef PACK_API_SHIM_FACE_R_DIM
#define PACK_API_SHIM_FACE_R_DIM 16
#endif
// 1 for an output of partial faces, as the JIT sets pack_partial_face from the CB's tile.
#ifndef PACK_API_SHIM_PARTIAL_FACE
#define PACK_API_SHIM_PARTIAL_FACE 0
#endif

#ifndef DST_SYNC_MODE
#define DST_SYNC_MODE dest_sync
#endif
// The JIT's pack-thread define (genfiles.cpp): some CB of the kernel unpacks to DEST. MATH_FIDELITY comes from the test.
#ifndef LLK_UNPACK_TO_DEST_ANY
#define LLK_UNPACK_TO_DEST_ANY (unpack_to_dest ? 1 : 0)
#endif
#include "sanitizer/api.h"

// The JIT's arrays (genfiles.cpp): 255 for an unused CB, the outputs' values at PACK_API_SHIM_OUT(2), CB 0 and 1 the inputs.
#define PACK_API_SHIM_ROW(f)                                                                                                                               \
    f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11), f(12), f(13), f(14), f(15), f(16), f(17), f(18), f(19), f(20), f(21), f(22), \
        f(23), f(24), f(25), f(26), f(27), f(28), f(29), f(30), f(31), f(32), f(33), f(34), f(35), f(36), f(37), f(38), f(39), f(40), f(41), f(42), f(43), \
        f(44), f(45), f(46), f(47), f(48), f(49), f(50), f(51), f(52), f(53), f(54), f(55), f(56), f(57), f(58), f(59), f(60), f(61), f(62), f(63)
#define PACK_API_SHIM_OUT_OR(i, out, other) ((i) == PACK_API_SHIM_OUT || (i) == PACK_API_SHIM_OUT2 ? (out) : (other))
#define PACK_API_SHIM_OUT_FMT(i)            ((i) == PACK_API_SHIM_OUT2 ? PACK_API_SHIM_OUT2_FORMAT : PACK_OUT)
#define PACK_API_SHIM_SRC(i)                ((i) == PACK_API_SHIM_OUT2 ? PACK_API_SHIM_OUT2_SRC : PACK_API_SHIM_OUT_OR(i, PACK_IN, 255))
#define PACK_API_SHIM_DST(i)                PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_OUT_FMT(i), 255)
#define PACK_API_SHIM_UNPACK(i)             ((i) == 0 ? UNPACK_A_IN : ((i) == 1 ? UNPACK_B_IN : PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_OUT_FMT(i), 255)))
#define PACK_API_SHIM_NF(i)                 ((i) == PACK_API_SHIM_OUT2 ? PACK_API_SHIM_OUT2_NUM_FACES : PACK_API_SHIM_NUM_FACES)
#define PACK_API_SHIM_FACES(i)              PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_NF(i), 4)
#define PACK_API_SHIM_FACE_R(i)             PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_FACE_R_DIM, 16)
#define PACK_API_SHIM_ZERO(i)               0
#define PACK_API_SHIM_PARTIAL(i)            PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_PARTIAL_FACE, 0)
#define PACK_API_SHIM_TILE_R(i)             PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_FACE_R_DIM*(PACK_API_SHIM_NF(i) > 2 ? 2 : 1), 32)
#define PACK_API_SHIM_TILE_C(i)             PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_NF(i) == 1 ? 16 : 32, 32)
#define PACK_API_SHIM_FACES_R(i)            PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_NF(i) > 2 ? 2 : 1, 2)
#define PACK_API_SHIM_FACES_C(i)            PACK_API_SHIM_OUT_OR(i, PACK_API_SHIM_NF(i) == 1 ? 1 : 2, 2)

constexpr unsigned char pack_src_format[64]     = {PACK_API_SHIM_ROW(PACK_API_SHIM_SRC)};
constexpr unsigned char pack_dst_format[64]     = {PACK_API_SHIM_ROW(PACK_API_SHIM_DST)};
constexpr std::uint8_t pack_tile_num_faces[64]  = {PACK_API_SHIM_ROW(PACK_API_SHIM_FACES)};
constexpr std::uint8_t pack_partial_face[64]    = {PACK_API_SHIM_ROW(PACK_API_SHIM_PARTIAL)};
constexpr std::uint8_t pack_tile_face_r_dim[64] = {PACK_API_SHIM_ROW(PACK_API_SHIM_FACE_R)};
constexpr std::uint8_t pack_narrow_tile[64]     = {PACK_API_SHIM_ROW(PACK_API_SHIM_ZERO)};
constexpr std::uint8_t pack_tile_r_dim[64]      = {PACK_API_SHIM_ROW(PACK_API_SHIM_TILE_R)};
constexpr std::uint8_t pack_tile_c_dim[64]      = {PACK_API_SHIM_ROW(PACK_API_SHIM_TILE_C)};
constexpr std::uint8_t pack_num_faces_r_dim[64] = {PACK_API_SHIM_ROW(PACK_API_SHIM_FACES_R)};
constexpr std::uint8_t pack_num_faces_c_dim[64] = {PACK_API_SHIM_ROW(PACK_API_SHIM_FACES_C)};
constexpr std::uint8_t unpack_src_format[64]    = {PACK_API_SHIM_ROW(PACK_API_SHIM_UNPACK)};

// The firmware's cb_interface, sized to the CBs up to the last output: the metal header's 64 entries would take 2 KB of the
// kernel's local data, which production leaves to the firmware.
#define PACK_API_SHIM_LAST_CB (PACK_API_SHIM_OUT2 < 64 && PACK_API_SHIM_OUT2 > PACK_API_SHIM_OUT ? PACK_API_SHIM_OUT2 : PACK_API_SHIM_OUT)
extern "C" CBInterface pack_api_shim_cb_interface[PACK_API_SHIM_LAST_CB + 1];
__attribute__((used)) CBInterface pack_api_shim_cb_interface[PACK_API_SHIM_LAST_CB + 1];
asm(".globl cb_interface\n.set cb_interface, pack_api_shim_cb_interface");

#include "../llk_io/llk_outputs.h"

// The metal API's address of the next tile of an output (llk_pack_common_api.h).
template <bool out_of_order_output, PackMode pack_addr_mode = PackMode::Default>
inline std::uint32_t get_output_tile_address(std::uint8_t output_id, std::uint32_t output_tile_index)
{
    static_assert(
        pack_addr_mode == PackMode::Default || pack_addr_mode == PackMode::Untilize,
        "Pack tile address helper supports PackMode::Default and PackMode::Untilize only");
    LLK_ASSERT(output_id <= static_cast<std::uint32_t>(PACK_API_SHIM_LAST_CB), "CB index beyond the shim's cb_interface");
    std::uint32_t pack_tile_addr;
    if constexpr (out_of_order_output)
    {
        pack_tile_addr =
            get_local_cb_interface(output_id).fifo_wr_ptr + (std::uint32_t)(get_local_cb_interface(output_id).fifo_page_size) * output_tile_index - 1;
    }
    else
    {
        if constexpr (pack_addr_mode == PackMode::Untilize)
        {
            static_assert(pack_addr_mode != PackMode::Untilize, "Use llk_pack_untilize APIs for pack-untilize.");
        }
        else
        {
            pack_tile_addr = get_local_cb_interface(output_id).fifo_wr_ptr + get_local_cb_interface(output_id).fifo_wr_tile_ptr - 1;
            get_local_cb_interface(output_id).fifo_wr_tile_ptr += get_local_cb_interface(output_id).fifo_page_size;
        }
    }
    return pack_tile_addr;
}

#if __has_include("llk_pack_block.h")
#define PACK_API_SHIM_PR 1
#else
#define PACK_API_SHIM_PR 0
#endif

// The kernel's compute API traits (pack_math_context.h): a matmul API header, a pack-thread SFPU init header. They exist only
// where llk_pack_block.h does, so a tree without it sets nothing.
#if PACK_API_SHIM_PR && defined(PACK_API_SHIM_MATMUL)
namespace ckernel::packer
{
template <>
struct llk_pack_matmul_api<1>
{
    static constexpr bool value = true;
};

template <>
struct llk_pack_lofi_api<1>
{
    static constexpr bool value = MATH_FIDELITY == MathFidelity::LoFi;
};

// in0 is unpacker B, in1 unpacker A (production's CB 0 and CB 1)
template <>
struct llk_pack_in0_only32<1>
{
    static constexpr bool value =
        is_fp32_dest_acc_en && llk_pack_out32(static_cast<unsigned char>(UNPACK_B_IN)) && !llk_pack_out32(static_cast<unsigned char>(UNPACK_A_IN));
};
} // namespace ckernel::packer
#endif
#if PACK_API_SHIM_PR && defined(PACK_API_SHIM_SFPU)
namespace ckernel::packer
{
template <>
struct llk_pack_sfpu_api<1>
{
    static constexpr bool value = true;
};
} // namespace ckernel::packer
#endif

#if PACK_API_SHIM_PR
#include "llk_pack_block.h"
#endif

#if PACK_API_SHIM_PR
namespace ckernel::packer
{
// the shim runs production's release (llk_pack_common_api.h), for every kernel, matmul or not: the late-offset release unless the call passes
// ReleaseOrder::EarlyOffset
template <>
inline constexpr bool pack_release_after_push<DstSync::SyncHalf> = true;
} // namespace ckernel::packer
#endif

#if __has_include("llk_fp32_dest_acc.h")
#include "llk_fp32_dest_acc.h"
#define PACK_API_SHIM_FP32_SWITCH 1
#endif

namespace pack_api_shim
{

#ifdef PACK_API_SHIM_FP32_SWITCH
// The compute API's llk_pack_wait_fp32_dest_acc (llk_pack_common_api.h): the run-time FP32 DEST switch's pack side.
inline void pack_wait_fp32_dest_acc(const bool enable)
{
    _llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(enable);
#ifdef LLK_PACK_SHARED_THRESHOLD_API
    // As llk_pack_wait_fp32_dest_acc: back at the kernel's mode, write the threshold word every pack CB shares again.
    constexpr ckernel::packer::llk_pack_threshold_t shared =
        ckernel::packer::llk_pack_shared_threshold<is_fp32_dest_acc_en, DST_SYNC_MODE>(pack_src_format, pack_dst_format);
    if constexpr (shared.shared)
    {
        if (enable == is_fp32_dest_acc_en)
        {
            ckernel::packer::reconfigure_exp_threshold_word(shared.bits);
        }
    }
#endif
#ifdef LLK_PACK_SHARED_DEST_RD_CTRL_API
    // And, where the kernel's pack reconfigure is a no-op, the dest_rd_ctrl word every pack CB shares: the run-time switch writes only Read_32b_data.
    constexpr ckernel::packer::llk_pack_dest_rd_ctrl_t shared_dest_rd_ctrl = ckernel::packer::llk_pack_shared_dest_rd_ctrl<is_fp32_dest_acc_en, DST_SYNC_MODE>(
        pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
    if constexpr (shared_dest_rd_ctrl.shared)
    {
        if (enable == is_fp32_dest_acc_en)
        {
            ckernel::packer::reconfigure_dest_rd_ctrl_word(shared_dest_rd_ctrl.bits);
        }
    }
#endif
#ifdef LLK_PACK_LIVE_OUTPUT
    ckernel::packer::llk_pack_live_forget();
#endif
}
#endif

// A CB of num_pages pages of page_words over L1 from wr_ptr, empty, as the firmware sets one up; in 16 byte words, as
// the metal CB pointers.
inline void cb_bind(const std::uint32_t cb, const std::uint32_t wr_ptr, const std::uint32_t page_words, const std::uint32_t num_pages)
{
    LLK_ASSERT(cb <= static_cast<std::uint32_t>(PACK_API_SHIM_LAST_CB), "CB index beyond the shim's cb_interface");
    LocalCBInterface& c = get_local_cb_interface(cb);
    c.fifo_page_size    = page_words;
    c.fifo_num_pages    = num_pages;
    c.fifo_size         = page_words * num_pages;
    c.fifo_wr_ptr       = wr_ptr;
    c.fifo_rd_ptr       = wr_ptr;
    c.fifo_limit        = wr_ptr + c.fifo_size;
    c.fifo_wr_tile_ptr  = 0;
}

// cb_push_back's pointer moves on the pack thread (llk_push_tiles), with its bounds asserts.
inline void cb_push_back(const std::uint32_t cb, const std::uint32_t num_tiles)
{
    LLK_ASSERT(cb <= static_cast<std::uint32_t>(PACK_API_SHIM_LAST_CB), "CB index beyond the shim's cb_interface");
    LocalCBInterface& c           = get_local_cb_interface(cb);
    const std::uint32_t num_words = num_tiles * c.fifo_page_size;
    LLK_ASSERT(c.fifo_wr_ptr < c.fifo_limit, "CB push_back: fifo_wr_ptr already at or past fifo_limit");
    LLK_ASSERT(c.fifo_limit - c.fifo_wr_ptr >= num_words, "CB push_back: fifo_wr_ptr would exceed fifo_limit");
    c.fifo_wr_ptr += num_words;
    c.fifo_wr_tile_ptr = 0;
    if (c.fifo_wr_ptr >= c.fifo_limit)
    {
        c.fifo_wr_ptr -= c.fifo_size;
    }
    // A compute kernel's block loop holds opaque code (CB waits, noinline reconfigures), so the pack state lives in memory.
    asm volatile("" ::: "memory");
}

// The M arm: llk_matmul_pack's per-tile loop, with the destination written the way main does (mutex_ADC and rmw_dest off).
template <bool is_fp32_dest_acc_en>
inline void main_pack_block(const std::uint32_t start_tile_index, const std::uint32_t output, const std::uint32_t ntiles)
{
    const std::uint8_t output_id = get_output_id(output);
    for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++)
    {
        const std::uint32_t pack_tile_addr = get_output_tile_address<false, PackMode::Default>(output_id, 0);
#if PACK_API_SHIM_PR
        _llk_pack_<DST_SYNC_MODE, is_fp32_dest_acc_en, PackMode::Default, false, false>(tile_index, pack_tile_addr);
#else
        _llk_pack_<DST_SYNC_MODE, is_fp32_dest_acc_en, PackMode::Default>(tile_index, pack_tile_addr);
#endif
    }
}

// Main's llk_pack_init (llk_pack_tile_api.h, both overloads; its llk_pack_init_impl is _llk_pack_init_ alone).
template <PackMode pack_mode = PackMode::Default, bool zero_output = false, bool skip_addrmod_config = false, bool skip_packer_strides = false>
inline void main_pack_init(const std::uint32_t pack_output, const std::uint32_t num_tiles = 1, [[maybe_unused]] const std::uint32_t input_operand = 0)
{
    const std::uint32_t output_id = get_output_id(pack_output);
    LLK_ASSERT(output_id <= static_cast<std::uint32_t>(PACK_API_SHIM_LAST_CB), "CB index beyond the shim's cb_interface");
    if constexpr (!skip_addrmod_config)
    {
        LLK_ASSERT_BLOCK(are_packers_configured_correctly(pack_src_format[output_id], pack_dst_format[output_id]));
    }
    bool is_input_8bit_format = false;
    if constexpr (pack_mode == PackMode::Tilize)
    {
        is_input_8bit_format = IS_8BIT_FORMAT(static_cast<std::uint32_t>(unpack_src_format[input_operand]));
    }
    _llk_pack_init_<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides>(
        pack_src_format[output_id],
        get_output_face_r_dim(output_id),
        get_output_tile_c_dim(output_id),
        get_output_num_faces(output_id),
        num_tiles,
        is_input_8bit_format);
}

// The compute API's llk_pack_init overloads (llk_pack_tile_api.h): llk_pack_init_of_output (llk_pack_block_tile.h) where the tree has
// llk_pack_block.h, main's llk_pack_init otherwise;
// counted: an overload that passes a tile count.
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted>
inline void pack_init_body(const std::uint32_t pack_output, const std::uint32_t num_tiles, [[maybe_unused]] const std::uint32_t input_operand)
{
#if PACK_API_SHIM_PR
    const std::uint32_t output_id = get_output_id(pack_output);
    if constexpr (!skip_addrmod_config)
    {
        LLK_ASSERT_BLOCK(are_packers_configured_correctly(pack_src_format[output_id], pack_dst_format[output_id]));
    }
    bool is_input_8bit_format = false;
    if constexpr (pack_mode == PackMode::Tilize)
    {
        is_input_8bit_format = IS_8BIT_FORMAT(static_cast<std::uint32_t>(unpack_src_format[input_operand]));
    }
    llk_pack_init_of_output<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted, is_fp32_dest_acc_en>(
        output_id, num_tiles, is_input_8bit_format);
#else
    main_pack_init<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides>(pack_output, num_tiles, input_operand);
#endif
}

template <PackMode pack_mode = PackMode::Default, bool zero_output = false, bool skip_addrmod_config = false, bool skip_packer_strides = false>
inline void pack_init(const std::uint32_t pack_output, const std::uint32_t num_tiles, const std::uint32_t input_operand)
{
    pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, true>(pack_output, num_tiles, input_operand);
}

template <PackMode pack_mode = PackMode::Default, bool zero_output = false, bool skip_addrmod_config = false, bool skip_packer_strides = false>
inline void pack_init(const std::uint32_t pack_output, const std::uint32_t num_tiles)
{
    pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, true>(pack_output, num_tiles, 0);
}

template <PackMode pack_mode = PackMode::Default, bool zero_output = false, bool skip_addrmod_config = false, bool skip_packer_strides = false>
inline void pack_init(const std::uint32_t pack_output)
{
    pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, false>(pack_output, 1, 0);
}

#if PACK_API_SHIM_PR
// The compute API's llk_pack_hw_configure (llk_pack_common_api.h), the output's page in 16 byte words.
template <bool is_fp32_dest_acc_en>
inline void pack_hw_configure(const std::uint32_t pack_output, const std::uint32_t tile_size)
{
    const std::uint32_t output_id  = get_output_id(pack_output);
    const std::uint32_t face_r_dim = get_output_face_r_dim(output_id);
    const std::uint32_t tile_c_dim = get_output_tile_c_dim(output_id);
    const std::uint32_t num_faces  = get_output_num_faces(output_id);
    _llk_pack_hw_configure_<is_fp32_dest_acc_en, PackMode::Default>(
        pack_src_format[output_id], pack_dst_format[output_id], tile_size, face_r_dim, tile_c_dim, num_faces, get_output_partial_face(output_id), 0);
    llk_pack_hw_configure_live<is_fp32_dest_acc_en>(face_r_dim, tile_c_dim, num_faces);
}
#endif

#ifdef LLK_PACK_MASK_OK_API
// llk_pack_mask_ok (llk_pack_common_api.h): the same ckernel::packer::llk_pack_mask_ok_at, with this test's FP32 DEST mode as the kernel's.
template <bool is_fp32_dest_acc_en_call>
constexpr bool pack_mask_ok()
{
    return ckernel::packer::llk_pack_mask_ok_at<is_fp32_dest_acc_en_call, static_cast<bool>(is_fp32_dest_acc_en)>();
}
#else
template <bool is_fp32_dest_acc_en_call>
constexpr bool pack_mask_ok()
{
    return true;
}
#endif

#if PACK_API_SHIM_PR && defined(LLK_PACK_RECONFIG_SKIP_ALL_API)
// The compute API's one-tile wait form takes a run-time output's immediates from a table of the kernel's (input, output, face count)
// profiles: llk_pack_reconfig_table_ok and llk_pack_reconfig_table_case in llk_pack_common_api.h, which call ckernel::packer's of the
// same name (cpack_common.h) with the kernel's arrays, as these do with this test's.
#if defined(LLK_SIZE_MODE)
constexpr bool shim_size_mode = true;
#else
constexpr bool shim_size_mode = false;
#endif
template <bool is_fp32_dest_acc_en, bool gate>
constexpr bool pack_reconfig_table_ok()
{
    return ckernel::packer::llk_pack_reconfig_table_ok<
        is_fp32_dest_acc_en,
        DST_SYNC_MODE,
        gate,
        pack_mask_ok<is_fp32_dest_acc_en>(),
        shim_size_mode,
        pack_src_format,
        pack_dst_format,
        pack_tile_num_faces,
        pack_partial_face>();
}

template <bool is_fp32_dest_acc_en, std::uint32_t k>
inline bool pack_reconfig_table_case(const std::uint32_t src, const std::uint32_t dst, const std::uint32_t faces)
{
    return ckernel::packer::llk_pack_reconfig_table_case<
        is_fp32_dest_acc_en,
        DST_SYNC_MODE,
        false,
        k,
        pack_src_format,
        pack_dst_format,
        pack_tile_num_faces,
        pack_partial_face>(src, dst, faces);
}
#endif

// The compute API's llk_pack_reconfig_data_format(new_output) (llk_pack_common_api.h), with the LLK's skip mask.
template <bool is_fp32_dest_acc_en, bool gate = true, bool inl = false>
inline void pack_reconfig_data_format_body(const std::uint32_t new_output)
{
    const std::uint32_t output_id  = get_output_id(new_output);
    const std::uint32_t tile_c_dim = get_output_tile_c_dim(output_id);
    const std::uint32_t num_faces  = get_output_num_faces(output_id);
    LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(is_fp32_dest_acc_en);
#if PACK_API_SHIM_PR
    if constexpr (!gate)
    {
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::UNPACK0);
    }
#ifdef LLK_PACK_RECONFIG_SKIP_ALL_API
    // mask 0 (the full reconfigure) where llk_pack_mask_ok is false, as the compute API
    constexpr std::uint32_t skip = pack_mask_ok<is_fp32_dest_acc_en>() ? ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
        pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) : 0;
#else
    constexpr std::uint32_t skip = 0; // the LLK of this tree has no skip mask to compute
#endif
#ifdef LLK_PACK_RECONFIG_SKIP_ALL_API
    if constexpr (inl && pack_reconfig_table_ok<is_fp32_dest_acc_en, gate>())
    {
        // the one-tile wait form: the output's profile picks the immediates, any other output the masked reconfigure below
        if (pack_reconfig_table_case<is_fp32_dest_acc_en, 0>(pack_src_format[output_id], pack_dst_format[output_id], pack_tile_num_faces[output_id]))
        {
            return;
        }
    }
#endif
    _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, skip, inl>(
#else
    _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en>(
#endif
        pack_src_format[output_id],
        pack_dst_format[output_id],
        get_local_cb_interface(output_id).fifo_page_size,
        tile_c_dim,
        num_faces,
        false /* partial_face */);
}

#if PACK_API_SHIM_PR && defined(LLK_PACK_LIVE_OUTPUT) && defined(LLK_PACK_LATE_START)
// llk_pack_live_skip (llk_pack_common_api.h); the harness has no size mode. Trees without the late start marker build the
// shim without it.
template <bool is_fp32_dest_acc_en>
constexpr bool pack_live_skip()
{
    constexpr bool skip_all = (ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), /*gate=*/true>(
                                   pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) &
                               ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0;
    return pack_mask_ok<is_fp32_dest_acc_en>() && !skip_all && !ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>() &&
           !(DST_SYNC_MODE == DstSync::SyncHalf &&
             ckernel::packer::llk_pack_late_start<static_cast<std::uint32_t>(is_fp32_dest_acc_en)>(is_fp32_dest_acc_en));
}

// llk_pack_live_one_format_of and llk_pack_live_class (llk_pack_common_api.h), as production has them: the kernel's reconfigure marks
// (llk_pack_out_set, the front end's PACK_RECONFIG_MARK) all name outputs of one pack format, and the live byte of an output is
// 1 + the first output of the same pack configuration, so a reconfigure between two CBs of one class writes nothing.
template <std::uint32_t dep, int... n>
constexpr bool pack_live_one_format_of(std::integer_sequence<int, n...>)
{
    constexpr bool m[] = {ckernel::packer::llk_pack_out_marked<ckernel::packer::LLK_PACK_MARK_BASE + n, dep>(0)...};
    if (ckernel::packer::llk_pack_out_marked<ckernel::packer::LLK_PACK_MARK_BASE + ckernel::packer::LLK_PACK_MARK_RUNTIME, dep>(0))
    {
        return false;
    }
    constexpr DstSync sync = static_cast<DstSync>(static_cast<std::uint32_t>(DST_SYNC_MODE) + dep * 0);
    constexpr int tag      = static_cast<int>(dep * 0);
    if (ckernel::packer::pack_fast_tilize_linked<sync> || ckernel::packer::pack_fast_untilize_linked<sync> ||
        ckernel::packer::pack_strides_writer<tag + ckernel::packer::LLK_PACK_TAG_UNTILIZE> ||
        ckernel::packer::pack_strides_writer<tag + ckernel::packer::LLK_PACK_TAG_TILIZE>)
    {
        return false;
    }
    int f = -1;
    for (int i = 0; i < static_cast<int>(sizeof...(n)); i++)
    {
        if (m[i])
        {
            if (f >= 0 && pack_dst_format[i] != f)
            {
                return false;
            }
            f = pack_dst_format[i];
        }
    }
    return true;
}

template <std::uint32_t dep>
constexpr bool pack_live_one_format()
{
    return pack_live_one_format_of<dep>(std::make_integer_sequence<int, sizeof(pack_dst_format)>{});
}

template <std::uint32_t o>
constexpr std::uint8_t pack_live_class()
{
    for (std::uint32_t i = 0; i < o; i++)
    {
        if (pack_src_format[i] == pack_src_format[o] && pack_dst_format[i] == pack_dst_format[o] && pack_tile_num_faces[i] == pack_tile_num_faces[o] &&
            pack_partial_face[i] == pack_partial_face[o] && pack_tile_face_r_dim[i] == pack_tile_face_r_dim[o] && pack_narrow_tile[i] == pack_narrow_tile[o] &&
            pack_tile_r_dim[i] == pack_tile_r_dim[o] && pack_tile_c_dim[i] == pack_tile_c_dim[o])
        {
            return static_cast<std::uint8_t>(i + 1);
        }
    }
    return static_cast<std::uint8_t>(o + 1);
}
#endif

template <bool is_fp32_dest_acc_en>
inline void pack_reconfig_data_format(const std::uint32_t new_output)
{
#if PACK_API_SHIM_PR
    if constexpr (ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>())
    {
        constexpr int kind = ckernel::packer::llk_pack_out32_kind(pack_dst_format);
        if constexpr (kind == 0)
        {
            pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false>(new_output);
            return;
        }
        else if constexpr (kind == 2)
        {
            if (!ckernel::packer::llk_pack_out32(pack_dst_format[get_output_id(new_output)]))
            {
                pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false>(new_output);
                return;
            }
        }
        if (ckernel::packer::pack_short_block)
        {
            pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false, /*inl=*/true>(new_output);
            return;
        }
    }
#endif
    pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/true>(new_output);
}

#if PACK_API_SHIM_PR
// llk_pack_assert_block_flags_of_output (llk_pack_common_api.h): the block pack flags describe the output now current.
__attribute__((always_inline)) inline void pack_assert_block_flags_of_output(const std::uint32_t output_id)
{
    LLK_ASSERT_BLOCK(ckernel::packer::llk_assert_pack_block_faces4 = get_output_num_faces(output_id) == 4 && get_output_face_r_dim(output_id) == FACE_R_DIM);
    LLK_ASSERT_BLOCK(ckernel::packer::llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format[output_id]));
}

// The compute API's pack_reconfig_data_format(cb) with a constant cb (llk_pack_reconfig_data_format_ct): the immediate reconfigure.
template <bool is_fp32_dest_acc_en, std::uint32_t new_output, bool gate, bool inl = false, bool wait = !gate>
__attribute__((always_inline)) inline void pack_reconfig_data_format_gate()
{
    constexpr ckernel::packer::llk_pack_reconfig_imm_t imm =
        ckernel::packer::llk_pack_reconfig_imm<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
            pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
    constexpr bool skip_all = (ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
                                   pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) &
                               ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0;
    if constexpr (
        !pack_mask_ok<is_fp32_dest_acc_en>() || !imm.ok || skip_all || new_output >= sizeof(pack_dst_format) || pack_src_format[new_output] == static_cast<unsigned char>(DataFormat::Invalid) ||
        pack_dst_format[new_output] == static_cast<unsigned char>(DataFormat::Invalid))
    {
        pack_reconfig_data_format_body<is_fp32_dest_acc_en, gate, inl>(new_output);
    }
    else
    {
        LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(is_fp32_dest_acc_en);
        if constexpr (wait)
        {
            TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::UNPACK0);
        }
        ckernel::packer::reconfig_packer_data_format_imm_and_state<
            is_fp32_dest_acc_en,
            imm.strides_full,
            imm.format,
            imm.section,
            imm.lf8,
            imm.threshold,
            imm.dstacc,
            imm.ystride,
            imm.zwstride,
            pack_src_format[new_output],
            pack_dst_format[new_output],
            pack_tile_num_faces[new_output]>();
    }
}

template <bool is_fp32_dest_acc_en, std::uint32_t new_output>
__attribute__((always_inline)) inline void pack_reconfig_data_format()
{
    if constexpr (ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>() && new_output < sizeof(pack_dst_format))
    {
        if constexpr (ckernel::packer::llk_pack_out32(pack_dst_format[new_output]))
        {
            if (ckernel::packer::pack_short_block)
            {
                pack_reconfig_data_format_gate<is_fp32_dest_acc_en, new_output, /*gate=*/false, /*inl=*/true>();
            }
            else
            {
                pack_reconfig_data_format_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
            }
        }
        else
        {
            pack_reconfig_data_format_gate<is_fp32_dest_acc_en, new_output, /*gate=*/false>();
        }
    }
#if defined(LLK_PACK_LIVE_OUTPUT) && defined(LLK_PACK_LATE_START)
    else if constexpr (pack_live_skip<is_fp32_dest_acc_en>() && pack_live_one_format<new_output>())
    {
        constexpr std::uint8_t live = pack_live_class<new_output>();
        if (ckernel::packer::pack_live_output != live)
        {
            pack_reconfig_data_format_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
            ckernel::packer::pack_live_output = live;
        }
        else
        {
            // A skipped repeat keeps the live output, but the reduce mask writer changes the pack_reads_per_xy_plane counter without
            // clearing it: the write path asserts the counter is 1, so the skipped repeat does too (debug builds only).
            LLK_ASSERT(
                ckernel::packer::is_pack_reads_per_xy_plane(1), "pack_reads_per_xy_plane must be 1; clear the reduce mask before reconfiguring.");
        }
        // A skipped repeat writes nothing; the block pack flags still describe the output now current.
        pack_assert_block_flags_of_output(new_output);
    }
#endif
    else
    {
        pack_reconfig_data_format_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
    }
}

// The compute API's pack_reconfig_data_format(old_cb, new_cb) with both cbs constant (llk_pack_reconfig_data_format_ct2<fp32, old, new>): the
// reconfigure only between different output formats, and the block pack flags of the new output otherwise.
template <bool is_fp32_dest_acc_en, std::uint32_t old_output, std::uint32_t new_output>
__attribute__((always_inline)) inline void pack_reconfig_data_format()
{
    static_assert(old_output < sizeof(pack_dst_format) && new_output < sizeof(pack_dst_format), "the shim takes constant outputs inside the arrays");
    if constexpr (
        (pack_dst_format[old_output] != pack_dst_format[new_output]) && (pack_dst_format[old_output] != static_cast<unsigned char>(DataFormat::Invalid)) &&
        (pack_dst_format[new_output] != static_cast<unsigned char>(DataFormat::Invalid)))
    {
        pack_reconfig_data_format<is_fp32_dest_acc_en, new_output>();
    }
    else if constexpr (pack_dst_format[new_output] != static_cast<unsigned char>(DataFormat::Invalid))
    {
        pack_assert_block_flags_of_output(new_output);
    }
}

// The compute API's pack_block<ntiles, acc, kt>: the form tables, or arm_form ('T', 'B', 'W') as a constant output that always takes it.
template <std::uint32_t ntiles, bool is_fp32_dest_acc_en, std::uint32_t matmul_kt = 0, char arm_form = 0>
__attribute__((always_inline)) inline void pack_block(const std::uint32_t start_tile_index, const std::uint32_t output)
{
    llk_pack_block<ntiles, is_fp32_dest_acc_en, false, matmul_kt, arm_form>(start_tile_index, output);
}
#endif

} // namespace pack_api_shim

#endif
