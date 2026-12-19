// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-PACK-UNTILIZE (D-02): llk::pack<pack_modifiers{.untilize = true}>(Dest src [32, 32 BLOCK], row-major dst view).
// One kernel body for all three threads. The input is R tile rows of FULL tiles (tile order); each tile row goes
// through Dest in FULL / BLOCK blocks of BLOCK tiles; each block is packed as 32 rows of BLOCK*32 datums into the
// row-major output [32 R, 32 FULL] (row stride FULL*32 datums) — LLK1 pack_untilize_block<BLOCK, FULL>.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy producer, pack_untilize_init<BLOCK, FULL> (+ Blackhole Dest remap on math),
//                     pack_untilize_block, pack_untilize_uninit
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy producer (and Dest remap) and Dest sync; llk::pack<.untilize> of the section
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, Dest ring, llk::pack<.untilize> into a narrow<> view of the output

#include <cstdint>

#include "llk1_ref_fpu.h" // params.h: formats, R, FULL, BLOCK, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static_assert(FULL % BLOCK == 0, "FULL must be a multiple of BLOCK");
constexpr std::uint32_t BLOCKS_PER_ROW = FULL / BLOCK;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                       ? DataFormat::Float32
                                                                                   : DataFormat::Float16_b;
constexpr std::uint32_t T       = llk::default_tile_dim;

inline constexpr auto& src_spec = llk::l1_spec<T, BLOCK * T, in_format>;
inline constexpr auto& acc_spec = llk::dst_spec<T, BLOCK * T, acc_format>;
inline constexpr auto& out_spec = llk::l1_row_major_spec<R * T, FULL * T, out_format>;
inline constexpr llk::pack_modifiers mods {.untilize = true};

/// Block k of tile row r of the row-major output: rows keep the full width's stride (CONTRACT.md OP-PACK-UNTILIZE).
template <class O>
inline auto out_block(const O& out, std::uint32_t r, std::uint32_t k)
{
    return llk::narrow<llk::Cols, BLOCK>(llk::narrow<llk::Rows, 1>(out, r), k * BLOCK);
}

static_assert(llk::is_row_major(out_spec.shape));
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, mods>.plan.pack.untilize);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, mods>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if LLK2_TEST_IMPL == 2
    using AccRing  = llk::DestRing<acc_spec>;
    const auto out = llk::Tensor<out_spec>(params.buffer_Res[0]);
    for (std::uint32_t r = 0; r < R; ++r)
    {
        for (std::uint32_t k = 0; k < BLOCKS_PER_ROW; ++k)
        {
            const auto x = llk::Tensor<src_spec>(params.buffer_A[r * FULL + k * BLOCK]);
            const auto y = llk::copy(x, llk::reserve_back<AccRing>());
            llk::pack<mods>(y, out_block(out, r, k));
            llk::release(y);
        }
    }
#else
    // Output byte address of block k of tile row r (pack_untilize_test.cpp's functional_pack_address, in bytes).
    constexpr DataFormat pack_out   = static_cast<DataFormat>(PACK_OUT);
    const std::uint32_t datum_bytes = (pack_out == DataFormat::Float32 || pack_out == DataFormat::Int32 || pack_out == DataFormat::UInt32)       ? 4
                                      : (pack_out == DataFormat::Float16_b || pack_out == DataFormat::Float16 || pack_out == DataFormat::UInt16) ? 2
                                                                                                                                                 : 1;
    const std::uint32_t row_bytes   = FULL * 1024 * datum_bytes;
    const std::uint32_t block_bytes = BLOCK * 32 * datum_bytes;

    llk1_ref::hw_configure_untilize(1024 /* tile_size, as pack_untilize_test.cpp */, LLK2_TEST_IMPL == 0);
    llk1_ref::copy_init<false>();
    llk1_ref::dest_remap(true);
#if LLK2_TEST_IMPL == 0
    llk1_ref::untilize_init<BLOCK, FULL>();
#else
    const auto out = llk::Tensor<out_spec>(params.buffer_Res[0]);
#endif
    std::uint32_t n = 0;
    for (std::uint32_t r = 0; r < R; ++r)
    {
        for (std::uint32_t k = 0; k < BLOCKS_PER_ROW; ++k, ++n)
        {
            llk1_ref::tile_regs_acquire();
            for (std::uint32_t t = 0; t < BLOCK; ++t)
            {
                llk1_ref::copy_tile(params.buffer_A[r * FULL + k * BLOCK + t], t);
            }
            llk1_ref::tile_regs_commit();
            llk1_ref::tile_regs_wait();
#if LLK2_TEST_IMPL == 0
            llk1_ref::untilize_block<BLOCK, FULL>(params.buffer_Res[0] + r * row_bytes + k * block_bytes);
#else
            llk::pack<mods>(llk::Tensor<acc_spec>(llk1_ref::section_row(n)), out_block(out, r, k));
#endif
            llk1_ref::tile_regs_release();
        }
    }
#if LLK2_TEST_IMPL == 0
    llk1_ref::untilize_uninit();
#endif
    llk1_ref::dest_remap(false);
    (void)n;
    (void)row_bytes;
    (void)block_bytes;
#endif
}
