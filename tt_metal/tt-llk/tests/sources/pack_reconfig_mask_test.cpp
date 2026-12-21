// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The compute API's reconfigure with the skip mask (pack_api_shim.h, pack_reconfig_data_format_body) between two outputs, against
// the unmasked reconfigure (llk_pack_reconfig_data_format_wrapper): uniform output formats (every write skipped), different
// formats (a partial mask), after another pack program wrote the fields (Blackhole), and with no init between the reconfigure and the
// packs (case n, as the compute API's reconfigure is followed by packs). The cases (mask_case) are named in test_pack_reconfig_mask.py;
// every block packs NT tiles of the input to output A (even blocks) or B (odd blocks).

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

namespace
{
constexpr std::uint32_t NT = 4; // tiles per block, as many as a 32 bit DEST holds per half section
} // namespace

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
    const Operand& buffer_A = params.buffer_A;
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
    _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, false /* unpack_to_dest */>(
        0, 0, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.unpack_A_src, formats.unpack_A_dst);
    for (std::uint32_t block = 0; block < MASK_BLOCKS; block++)
    {
        for (std::uint32_t t = 0; t < NT; t++)
        {
            _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, false /* unpack_to_dest */>(
                L1_ADDRESS(buffer_A[block * NT + t]), formats.unpack_A_src, formats.unpack_A_dst);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
    for (std::uint32_t block = 0; block < MASK_BLOCKS; block++)
    {
        _llk_math_wait_for_dest_available_<dest_sync>();
        for (std::uint32_t t = 0; t < NT; t++)
        {
            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, false>(
                t, formats.math, formats.math, ckernel::DEFAULT_TENSOR_SHAPE);
        }
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

// No wrappers or untilize headers here: they link other stride writers, which keep the skip all mask off. Only case w links one.
#ifdef MASK_WRITER
#include "experimental/llk_fast_untilize_common.h"
#include "experimental/llk_pack_fast_untilize.h"
#endif
#include "llk_pack.h"
using ckernel::PackMode;
#include "llk_pack_common.h"
#include "params.h"
// Outputs A (CB 16, the test's output format) and B (CB 17, mask_pack_dst from mask_pack_src) as the JIT's arrays describe them.
#define PACK_API_SHIM_OUT2        17
#define PACK_API_SHIM_OUT2_FORMAT ckernel::to_underlying(mask_pack_dst)
#define PACK_API_SHIM_OUT2_SRC    ckernel::to_underlying(mask_pack_src)
#include "pack_api_shim.h"

#if defined(ARCH_BLACKHOLE) && PACK_API_SHIM_PR
// Cases m and n link no other writer of the fields; they differ in the init after the reconfigure (m: one, n: none).
constexpr bool mask_plain = mask_case == 'm' || mask_case == 'n';
// The mask this kernel's arrays give the reconfigure to B: with uniform output formats and faces every write is skipped.
constexpr std::uint32_t mask_to_b = ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), /*gate=*/true>(
    pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
// Without another writer linked (case m), uniform output formats give the skip all mask and different formats do not.
static_assert(
    !mask_plain || !mask_uniform || (mask_to_b & ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0,
    "uniform output formats must give the skip all mask: this test would not run it");
static_assert(
    !mask_plain || mask_uniform || (mask_to_b & ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) == 0,
    "different output formats must not give the skip all mask: this test would not run a partial mask");

// An unused CB slot is an absent output: its hw_configure writes the default tile of four faces, so block-float CBs of fewer faces keep their
// reconfigure (compile time checks of the skip all mask, no hardware).
namespace skip_all_absent_check
{
constexpr unsigned char bfp8b      = static_cast<unsigned char>(DataFormat::Bfp8_b);
constexpr unsigned char f16b       = static_cast<unsigned char>(DataFormat::Float16_b);
constexpr unsigned char inv        = static_cast<unsigned char>(DataFormat::Invalid);
constexpr unsigned char bfp[4]     = {bfp8b, inv, bfp8b, inv};
constexpr unsigned char flt[4]     = {f16b, inv, f16b, inv};
constexpr std::uint8_t faces4[4]   = {4, 4, 4, 4};
constexpr std::uint8_t faces2[4]   = {2, 4, 2, 4};
constexpr std::uint8_t no_partial[4] = {0, 0, 0, 0};
constexpr std::uint32_t all        = ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL;
constexpr std::uint32_t bfp_four =
    ckernel::packer::llk_pack_reconfig_skip_all</*is_fp32_dest_acc_en=*/false, DST_SYNC_MODE, /*n=*/4, /*gate=*/true>(bfp, bfp, faces4, no_partial);
constexpr std::uint32_t bfp_two =
    ckernel::packer::llk_pack_reconfig_skip_all</*is_fp32_dest_acc_en=*/false, DST_SYNC_MODE, /*n=*/4, /*gate=*/true>(bfp, bfp, faces2, no_partial);
constexpr std::uint32_t flt_two =
    ckernel::packer::llk_pack_reconfig_skip_all</*is_fp32_dest_acc_en=*/false, DST_SYNC_MODE, /*n=*/4, /*gate=*/true>(flt, flt, faces2, no_partial);
static_assert(!mask_plain || (bfp_four & all) != 0, "four face block-float CBs next to an absent output keep the skip all mask");
static_assert(!mask_plain || (bfp_two & all) == 0, "two face block-float CBs next to an absent output must not: its hw_configure leaves a four face exponent section");
static_assert(!mask_plain || (flt_two & all) != 0, "a non block-float CB has no exponent section: two faces keep the skip all mask");
} // namespace skip_all_absent_check

static inline std::uint32_t mask_page_bytes(const std::uint32_t fmt)
{
    return fmt == static_cast<std::uint32_t>(DataFormat::Float32)
               ? 4096
               : (fmt == static_cast<std::uint32_t>(DataFormat::Bfp8_b) ? 1088 : (fmt == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3) ? 1024 : 2048));
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(ARCH_BLACKHOLE) && PACK_API_SHIM_PR
    const Operand& buffer_Res    = params.buffer_Res;
    constexpr std::uint32_t cb_a = PACK_API_SHIM_OUT, cb_b = PACK_API_SHIM_OUT2;
    const std::uint32_t fmt_a   = formats.pack_dst;
    const std::uint32_t fmt_b   = static_cast<std::uint32_t>(mask_pack_dst);
    const std::uint32_t src_b   = static_cast<std::uint32_t>(mask_pack_src);
    const std::uint32_t page_a  = mask_page_bytes(fmt_a);
    const std::uint32_t page_b  = mask_page_bytes(fmt_b);
    const std::uint32_t tiles_a = (MASK_BLOCKS / 2) * NT;
    const std::uint32_t base_a  = L1_ADDRESS(buffer_Res[0]);
    // output B starts at the next 1 KB after the tiles of A (the python side reads it from the same offset)
    const std::uint32_t base_b = base_a + ((tiles_a * page_a + 1023) & ~1023u) / 16;

    pack_api_shim::pack_hw_configure<is_fp32_dest_acc_en>(cb_a, page_a / 16);
    pack_api_shim::pack_init(cb_a);
    pack_api_shim::cb_bind(cb_a, base_a, page_a / 16, tiles_a);
    pack_api_shim::cb_bind(cb_b, base_b, page_b / 16, tiles_a);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    std::uint32_t cur = 0;
    for (std::uint32_t block = 0; block < MASK_BLOCKS; block++)
    {
        _llk_packer_wait_for_math_done_();
        const std::uint32_t out = block & 1;
        if (out != cur)
        {
#ifdef MASK_WRITER
            {
                // another pack program wrote the fields the reconfigure writes (fast untilize leaves its own)
                ckernel::_llk_pack_fast_untilize_init_<ckernel::FAST_UNTILIZE_MAX_UNIT_DIM, NT>(formats.pack_src, formats.pack_dst);
                ckernel::_llk_pack_fast_untilize_uninit_(formats.pack_src);
                _llk_init_packer_dest_offset_registers_<dest_sync>();
            }
#endif
            if constexpr (mask_case == 'u')
            {
                // the full reconfigure, every write
                _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en>(
                    out ? src_b : static_cast<std::uint32_t>(formats.pack_src), out ? fmt_b : fmt_a, out ? page_b : page_a);
            }
            else
            {
                // the compute API's reconfigure with the skip mask
                pack_api_shim::pack_reconfig_data_format_body<is_fp32_dest_acc_en, true>(out ? cb_b : cb_a);
            }
            if constexpr (mask_case != 'n')
            {
                pack_api_shim::pack_init(out ? cb_b : cb_a);
            }
            cur = out;
        }
        const std::uint32_t page  = out ? page_b : page_a;
        const std::uint32_t addr0 = (out ? base_b : base_a) + (block >> 1) * NT * (page / 16);
        for (std::uint32_t tile = 0; tile < NT; ++tile)
        {
            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, addr0 + tile * (page / 16));
        }
        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
#endif
}

#endif
