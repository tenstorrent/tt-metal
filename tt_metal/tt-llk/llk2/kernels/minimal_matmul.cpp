// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/kernels/compute_metal2.cpp, selected
// by MinimalMatmulDeviceOperation's factory (minimal_matmul_program_descriptor.cpp) behind the LLK 2.0 switch. Same
// DFBs, named compile-time args, runtime args and defines as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and
// LLK2_MATH_FIDELITY. Formats come from the DFB binding tokens.
//
// Per output block (M_block_tiles x N_block_tiles, the last M / N block of a core clamped at run time as in 1.0):
//   K loop   per K block, every subblock is one llk::matmul of rows<h>(in0 block) by cols<w>(in1 block) into a
//            Dest ring tensor, packed into its window of the intermediate block, the packer accumulating in L1
//            from the second K block on (1.0: matmul_block per K tile, pack_tile<true>, pack_reconfig_l1_acc).
//            A clamped subblock (h < subblock_h or w < subblock_w, 1.0's run-time rt_dim / ct_dim) dispatches to
//            the matmul of that compile-time shape.
//   epilogue over the whole block (as 1.0, also for a clamped one), a tile row at a time, `chunk` tiles per Dest
//            section (without the ternary: `epi_rows` tile rows per call when a whole tile row fits a section):
//     none              copy (through SrcA, 1.0's Default unpack mode) [+ gelu_tanh] -> out
//     FUSE_BIAS         add<Row>(intermediate, bias) [+ gelu_tanh] -> out
//     FUSE_TERNARY      [add<Row>(intermediate, bias) -> intermediate]; mul<Row or none>(intermediate, ternary_b)
//                       * scalar -> intermediate; add(intermediate, ternary_a) -> out (1.0's addcmul workaround)
// Not ported (the factory keeps 1.0 for them): FUSE_SWIGLU / swiglu_in_k_loop, TERNARY_B_IS_FLOAT32, MM_THROTTLE,
// activations other than gelu_tanh.

// Configured state between calls (spec draft A1, compile-time scope form): in the K loop's fast paths the first K
// block configures the subblock's matmul and pack plans once (llk::prepare_matmul, llk::prepare_pack) and every
// subblock matmul and pack then runs with .kept = true: between them the threads run only those two plans. The next
// K blocks of the N block keep it too (only dataflow calls between them). (Replaces round 1's run-time tag,
// LLK2_KEEP_CONFIGURED.) LLK2_MM_KEPT: 1 matmul and pack kept, 2 pack only, 0 configure on every call (as base).
// Default by compiler, measured (integ/work/RESULT.md): stock sfpi (GCC 16) 1, -2.3 .. -4.1 points per variant vs 0;
// Ivan's folding compiler (GCC 15) 0, where 1 costs up to 3 points on the variants with 2-3 N blocks per core.
#ifndef LLK2_MM_KEPT
#if defined(__GNUC__) && __GNUC__ >= 16
#define LLK2_MM_KEPT 1
#else
#define LLK2_MM_KEPT 0
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/configured.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"

#if defined(FUSE_SWIGLU) || defined(TERNARY_B_IS_FLOAT32) || defined(MM_THROTTLE)
#error "minimal_matmul 2.0: SwiGLU, a Float32 ternary gate and the matmul throttle are not ported (the factory keeps 1.0)"
#endif

namespace
{

constexpr std::uint32_t K_num_blocks      = get_arg(args::K_num_blocks);
constexpr std::uint32_t M_block_tiles     = get_arg(args::M_block_tiles);
constexpr std::uint32_t K_block_tiles     = get_arg(args::K_block_tiles);
constexpr std::uint32_t N_block_tiles     = get_arg(args::N_block_tiles);
constexpr std::uint32_t M_cores           = get_arg(args::M_cores);
constexpr std::uint32_t N_blocks_per_core = get_arg(args::N_blocks_per_core);
constexpr std::uint32_t subblock_h        = get_arg(args::subblock_h);
constexpr std::uint32_t subblock_w        = get_arg(args::subblock_w);
static_assert(get_arg(args::swiglu_in_k_loop) == 0, "minimal_matmul 2.0: SwiGLU is not ported");
static_assert(M_block_tiles % subblock_h == 0 && N_block_tiles % subblock_w == 0, "subblocks tile the block");

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr llk::DataFormat in0_format    = format_of(dfb::in0);
constexpr llk::DataFormat in1_format    = format_of(dfb::in1);
constexpr llk::DataFormat out_format    = format_of(dfb::out);
constexpr llk::DataFormat interm_format = format_of(dfb::intermediate);

constexpr const llk::Spec& in0_spec     = llk::l1_spec<32 * M_block_tiles, 32 * K_block_tiles, in0_format>;
constexpr const llk::Spec& in1_spec     = llk::l1_spec<32 * K_block_tiles, 32 * N_block_tiles, in1_format>;
constexpr const llk::Spec& interm_spec  = llk::l1_spec<32 * M_block_tiles, 32 * N_block_tiles, interm_format>;
constexpr const llk::Spec& out_row_spec = llk::l1_spec<32, 32 * N_block_tiles, out_format>;
#ifdef FUSE_BIAS
constexpr const llk::Spec& bias_spec = llk::l1_spec<32, 32 * N_block_tiles, format_of(dfb::in2)>;
#endif
#ifdef FUSE_TERNARY
constexpr const llk::Spec& ternary_a_row_spec = llk::l1_spec<32, 32 * N_block_tiles, format_of(dfb::ternary_a)>;
constexpr const llk::Spec& ternary_b_row_spec = llk::l1_spec<32, 32 * N_block_tiles, format_of(dfb::ternary_b)>;
#endif

// Epilogue tiles per Dest section: the largest divisor of the block width that fits a section.
constexpr std::uint32_t dest_section_tiles = llk::llk_lib::dest_section_space / 64;

constexpr std::uint32_t chunk_for(std::uint32_t n)
{
    std::uint32_t c = n < dest_section_tiles ? n : dest_section_tiles;
    while (n % c != 0)
    {
        --c;
    }
    return c;
}

constexpr std::uint32_t chunk = chunk_for(N_block_tiles);
using ChunkRing               = llk::DestRing<llk::dst_spec<32, 32 * chunk, llk::kernel_dest_format>>;

// Non-ternary epilogue: when a whole tile row fits a section, the tile rows per call (the largest divisor of the
// block height that fits), so a narrow block is not one configure per tile row (2.0's per-call cost; 1.0 inits once
// per block). Out is then reserved and pushed that many rows at a time (1.0 reserves the block, pushes per row).
constexpr std::uint32_t epi_rows_for(std::uint32_t m, std::uint32_t n)
{
    std::uint32_t r = m;
    while (r > 1 && (m % r != 0 || r * n > dest_section_tiles))
    {
        --r;
    }
    return r;
}

constexpr std::uint32_t epi_rows         = chunk == N_block_tiles ? epi_rows_for(M_block_tiles, N_block_tiles) : 1;
using EpiRing                            = llk::DestRing<llk::dst_spec<32 * epi_rows, 32 * chunk, llk::kernel_dest_format>>;
constexpr const llk::Spec& out_rows_spec = llk::l1_spec<32 * epi_rows, 32 * N_block_tiles, out_format>;

// K-loop subblock of the 2.0 kernel: as wide as the block allows within a Dest section (the epilogue's chunk), then
// as tall as still fits. Each output tile still adds its K products in k order and is packed with the same L1
// accumulation, so any subblock shape gives 1.0's bits; a wider one holds one in0 tile per K step and streams the
// row of in1 tiles (fewer unpacks and runs than 2x2: 5 tiles for 4 products instead of 6) and packs contiguous tiles.
constexpr std::uint32_t kernel_sub_w = chunk;

constexpr std::uint32_t kernel_sub_h_for(std::uint32_t m, std::uint32_t w)
{
    std::uint32_t r = m;
    while (r > 1 && (m % r != 0 || r * w > dest_section_tiles))
    {
        --r;
    }
    return r;
}

constexpr std::uint32_t kernel_sub_h = kernel_sub_h_for(M_block_tiles, kernel_sub_w);

constexpr auto acc_pack     = llk::pack_modifiers {.l1_acc = llk::Toggle::Runtime};
constexpr auto row_bcast    = llk::eltwise_binary_modifiers {.bcast = llk::Broadcast::Row};
constexpr auto row_bcast_acc = llk::eltwise_binary_modifiers {.bcast = llk::Broadcast::Row, .accumulate = true};
constexpr auto through_srca = llk::copy_modifiers {.straight = false}; // 1.0's Default unpack mode

// v in [1, Max]: f(std::integral_constant<v>).
template <std::uint32_t Max, class F>
inline __attribute__((always_inline)) void with_const(const std::uint32_t v, const F& f)
{
    if constexpr (Max > 1)
    {
        if (v != Max)
        {
            with_const<Max - 1>(v, f);
            return;
        }
    }
    f(std::integral_constant<std::uint32_t, Max> {});
}

template <std::uint32_t H, std::uint32_t W>
using SubRing = llk::DestRing<llk::spec_object<llk::make_spec<32 * H, 32 * W, llk::kernel_dest_format, 32, 32>(llk::Storage::Dest)>>;

#if (defined(LLK2_NEGATIVE_CONTROL) && LLK2_NEGATIVE_CONTROL == 2) || !LLK2_MM_KEPT
constexpr bool mm_kept = false; // negative control 2: two matmuls of different K per subblock
#else
constexpr bool mm_kept = true;
#endif
constexpr bool mm_kept_matmul = mm_kept && LLK2_MM_KEPT != 2;

// Configures the H x W subblock's matmul and pack plans (spec A1): the K loop's subblocks then run kept.
template <std::uint32_t H, std::uint32_t W, class A, class B, class O>
inline __attribute__((always_inline)) void prepare_subblock(const A& a, const B& b, const O& o)
{
    if constexpr (mm_kept_matmul)
    {
        llk::prepare_matmul<llk::matmul_modifiers {}, llk::spec_of<decltype(llk::rows<H>(a, 0u))>, llk::spec_of<decltype(llk::cols<W>(b, 0u))>>();
    }
    llk::prepare_pack<acc_pack, llk::spec_of<decltype(llk::reserve_back<SubRing<H, W>>())>, llk::spec_of<decltype(llk::cols<W>(llk::rows<H>(o, 0u), 0u))>>();
}

// One H x W subblock over the K block: matmul into a Dest ring tensor, packed into its window of the
// intermediate block (accumulating in L1 when l1_acc). Kept: the threads hold this subblock's plans.
template <std::uint32_t H, std::uint32_t W, bool Kept, class A, class B, class O>
inline __attribute__((always_inline)) void subblock(const A& a, const B& b, const O& o, const std::uint32_t m0, const std::uint32_t n0, const bool l1_acc)
{
    using Ring = SubRing<H, W>;
#if defined(LLK2_NEGATIVE_CONTROL) && LLK2_NEGATIVE_CONTROL == 2
    // Negative control 2 only (a test twin defines it): the K block's second half is summed before its first half.
    constexpr std::uint32_t kh = K_block_tiles / 2;
    const auto a_rows          = llk::rows<H>(a, m0);
    const auto b_cols          = llk::cols<W>(b, n0);
    auto y0                    = llk::matmul(llk::cols<K_block_tiles - kh>(a_rows, kh), llk::rows<K_block_tiles - kh>(b_cols, kh), llk::reserve_back<Ring>());
    auto y                     = llk::matmul(llk::cols<kh>(a_rows, 0), llk::rows<kh>(b_cols, 0), y0);
#else
    auto y = llk::matmul<llk::matmul_modifiers {.kept = Kept && mm_kept_matmul}>(llk::rows<H>(a, m0), llk::cols<W>(b, n0), llk::reserve_back<Ring>());
#endif
    llk::pack<llk::pack_modifiers {.l1_acc = llk::Toggle::Runtime, .kept = Kept}>(y, llk::cols<W>(llk::rows<H>(o, m0), n0), l1_acc);
    llk::release(y);
}

// 1.0's matmul_blocks: subblocks of h x w (h, w the clamped subblock sizes) over the current_M x current_N part.
template <class A, class B, class O>
inline __attribute__((always_inline)) void matmul_blocks(
    const A& a,
    const B& b,
    const O& o,
    const std::uint32_t current_M,
    const std::uint32_t current_N,
    const std::uint32_t h,
    const std::uint32_t w,
    const bool l1_acc)
{
    if constexpr (kernel_sub_h != subblock_h || kernel_sub_w != subblock_w)
    {
        // The kernel's own subblock (widest that fits a Dest section) where it tiles exactly the part 1.0 computes.
        if (h == subblock_h && w == subblock_w && current_M % subblock_h == 0 && current_N % subblock_w == 0 && current_M % kernel_sub_h == 0 &&
            current_N % kernel_sub_w == 0)
        {
            if (mm_kept && !l1_acc) // the N block's first K block
            {
                prepare_subblock<kernel_sub_h, kernel_sub_w>(a, b, o);
            }
            for (std::uint32_t m0 = 0; m0 < current_M; m0 += kernel_sub_h)
            {
                for (std::uint32_t n0 = 0; n0 < current_N; n0 += kernel_sub_w)
                {
                    subblock<kernel_sub_h, kernel_sub_w, mm_kept>(a, b, o, m0, n0, l1_acc);
                }
            }
            return;
        }
    }
    if (h == subblock_h && w == subblock_w)
    {
        if (mm_kept && !l1_acc)
        {
            prepare_subblock<subblock_h, subblock_w>(a, b, o);
        }
        for (std::uint32_t m0 = 0; m0 < current_M; m0 += subblock_h)
        {
            for (std::uint32_t n0 = 0; n0 < current_N; n0 += subblock_w)
            {
                subblock<subblock_h, subblock_w, mm_kept>(a, b, o, m0, n0, l1_acc);
            }
        }
        return;
    }
    // A clamped subblock: h < subblock_h means one subblock row (current_M < subblock_h), likewise for w.
    for (std::uint32_t m0 = 0; m0 < current_M; m0 += subblock_h)
    {
        for (std::uint32_t n0 = 0; n0 < current_N; n0 += subblock_w)
        {
            with_const<subblock_h>(
                h,
                [&](auto hc)
                { with_const<subblock_w>(w, [&](auto wc) { subblock<decltype(hc)::value, decltype(wc)::value, false>(a, b, o, m0, n0, l1_acc); }); });
        }
    }
}

// Tile row m, tiles n0 .. n0 + chunk of a [rows, N_block_tiles] L1 tensor.
template <class T>
inline __attribute__((always_inline)) auto row_chunk(const T& t, const std::uint32_t m, const std::uint32_t n0)
{
    return llk::cols<chunk>(llk::rows<1>(t, m), n0);
}

template <class T>
inline __attribute__((always_inline)) auto activation(const T& y)
{
#ifdef SFPU_OP_INIT_ACTIVATION
    // The factory selects 2.0 only for gelu_tanh_tile (fast = false); B1: the Polynomial form (see activation_on_pack).
    return llk::vec_gelu_tanh<llk::vec_modifiers {.form = llk::VecForm::Polynomial}>(y);
#else
    return y;
#endif
}

// The activation of the fused last K block, on the pack thread's SFPU: math moves on to the next section's add and
// matmul while pack runs it. Polynomial form (B1 bound, not 1.0's FP32 tanh): 0.5 x + s q(s) on |x| <= 3.5,
// max(x, 0) beyond; about a quarter of the FP32 tanh form's SFPU work. The packer narrows to the output format.
template <class T>
inline __attribute__((always_inline)) auto activation_on_pack(const T& y)
{
#ifdef SFPU_OP_INIT_ACTIVATION
    return llk::vec_gelu_tanh<llk::vec_modifiers {.form = llk::VecForm::Polynomial, .thread = llk::Thread::Pack}>(y);
#else
    return y;
#endif
}

// Spec experiment B1 (op-level accuracy bound, not 1.0's rounding):
// - fuse_last_k: with a bias and no ternary, the last K block starts each Dest section at partials + bias (one
//   add<Row> of K blocks 0..K-2 and the bias row), the matmul adds the last K block onto it, the activation runs on
//   the pack thread and the section is packed straight to out. No last L1-accumulate pack and no epilogue pass.
// - addcmul_one_pass: with a broadcast gate, out = (a + s b bias) + (s b) partials in one Dest pass per section
//   (add<Row>, then mul<Row, accumulate>), s b bias made once per block in the bias slot (s b in the gate slot when
//   s != 1), instead of 1.0's three passes and two L1 round trips of the intermediate.
#if defined(FUSE_BIAS) && !defined(FUSE_TERNARY) && !defined(LLK2_MM_NO_FUSE_LAST_K)
constexpr bool fuse_last_k = K_num_blocks > 1;
#else
constexpr bool fuse_last_k = false;
#endif
#if defined(FUSE_TERNARY) && !defined(LLK2_MM_NO_ADDCMUL_ONE_PASS)
constexpr bool addcmul_one_pass = true;
#else
constexpr bool addcmul_one_pass = false;
#endif

constexpr std::uint32_t fp32_one = 0x3f800000u;
// Which N blocks take the fused last K step: every block when a core has one N block per M block, else all but the
// last N block of each M block (that one gets the separate epilogue pass). Measured, not derived: with 2 or 3 N
// blocks per core, fusing the M block's last N block costs (v_526b638a ~17 us per M block; v_89c3cec5,
// v_01a28afb gain 2.5 and 0.9 points by not fusing it), and freeing the in0/in1 slots or the bias early does not
// change that; with one N block per core (v_b86cac23) fusing every block gains about 1.5 points.
#ifndef LLK2_MM_FUSE_WHEN
#define LLK2_MM_FUSE_WHEN(n_iter, n_blocks) ((n_iter) + 1 < (n_blocks) || (n_blocks) == 1)
#endif

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t in0_idx           = get_arg(args::in0_idx);
    const std::uint32_t N_start_tile      = get_arg(args::N_start_tile);
    const std::uint32_t N_end_tile        = get_arg(args::N_end_tile);
    const std::uint32_t M_tiles           = get_arg(args::M_tiles);
    const auto split                      = ttnn::runtime_length::uniform_split(M_tiles, M_cores, in0_idx, M_block_tiles);
    const std::uint32_t M_blocks_per_core = split.blocks_per_core;
    const std::uint32_t M_start_tile      = split.start;
    const std::uint32_t M_end_tile        = split.end;
#ifdef FUSE_TERNARY
    const std::uint32_t fused_ternary_scalar = get_arg(args::fused_ternary_scalar);
    const std::uint32_t broadcast_ternary_b  = get_arg(args::broadcast_ternary_b);
#endif

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    DataflowBuffer dfb_intermediate(dfb::intermediate);
#ifdef FUSE_BIAS
    DataflowBuffer dfb_in2(dfb::in2);
#endif
#ifdef FUSE_TERNARY
    DataflowBuffer dfb_ternary_a(dfb::ternary_a);
    DataflowBuffer dfb_ternary_b(dfb::ternary_b);
#endif

    for (std::uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++)
    {
        const std::uint32_t m_tile     = M_start_tile + m_block_iter * M_block_tiles;
        const std::uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
        const std::uint32_t current_M  = m_tile_end - m_tile;
        const std::uint32_t h          = std::min(current_M, subblock_h);

        for (std::uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++)
        {
            const std::uint32_t n_tile     = N_start_tile + n_block_iter * N_block_tiles;
            const std::uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
            const std::uint32_t current_N  = n_tile_end - n_tile;
            const std::uint32_t w          = std::min(current_N, subblock_w);

            // Accumulation buffer: the whole block, pushed after the last K block.
            auto acc_block = llk::reserve_back<interm_spec>(dfb_intermediate);
            const bool fuse_now               = fuse_last_k && LLK2_MM_FUSE_WHEN(n_block_iter, N_blocks_per_core);
            const std::uint32_t k_loop_blocks = fuse_now ? K_num_blocks - 1 : K_num_blocks;
            for (std::uint32_t k_block = 0; k_block < k_loop_blocks; k_block++)
            {
                auto a = llk::peek_front<in0_spec>(dfb_in0);
                auto b = llk::wait_front<in1_spec>(dfb_in1);
#if defined(LLK2_NEGATIVE_CONTROL) && LLK2_NEGATIVE_CONTROL == 1
                // Negative control 1 only (a test twin defines it): the last K block is dropped.
                if (k_block + 1 != K_num_blocks)
#endif
                    matmul_blocks(a, b, acc_block, current_M, current_N, h, w, k_block > 0);
                // On the last K block of every N block but the core's last, in0 stays for the next N block.
                const bool reuse_in0_block = k_block == K_num_blocks - 1 && n_block_iter < N_blocks_per_core - 1;
                if (!reuse_in0_block)
                {
                    llk::pop_front<in0_spec>(dfb_in0);
                }
                llk::release(b);
            }
            llk::release(acc_block);

#if !defined(FUSE_TERNARY)
            if (fuse_now)
            {
#ifdef FUSE_BIAS
                // The last K block with the epilogue, a tile row of chunk-wide sections at a time (the rows and the
                // chunks that hold this core's part of the block; out rows past it are pushed unwritten, the writer
                // drops them as it drops 1.0's garbage there).
                auto a        = llk::peek_front<in0_spec>(dfb_in0);
                auto b        = llk::wait_front<in1_spec>(dfb_in1);
                auto partials = llk::wait_front<interm_spec>(dfb_intermediate);
                auto bias     = llk::wait_front<bias_spec>(dfb_in2);
                for (std::uint32_t m = 0; m < M_block_tiles; m++)
                {
                    auto out_row = llk::reserve_back<out_row_spec>(dfb_out);
                    if (m < current_M)
                    {
                        for (std::uint32_t n0 = 0; n0 < current_N; n0 += chunk)
                        {
                            auto acc = llk::add<row_bcast>(row_chunk(partials, m, n0), llk::cols<chunk>(bias, n0), llk::reserve_back<ChunkRing>());
                            auto y   = llk::matmul(llk::rows<1>(a, m), llk::cols<chunk>(b, n0), acc);
                            auto z   = activation_on_pack(y);
                            llk::pack(z, llk::cols<chunk>(out_row, n0));
                            llk::release(z);
                        }
                    }
                    llk::release(out_row);
                }
                llk::release(bias);
                llk::release(partials);
                llk::release(b);
                if (n_block_iter + 1 == N_blocks_per_core) // else in0 stays for the next N block, as in the K loop
                {
                    llk::pop_front<in0_spec>(dfb_in0);
                }
#endif
                continue;
            }
            auto partials = llk::wait_front<interm_spec>(dfb_intermediate);
#ifdef FUSE_BIAS
            auto bias = llk::wait_front<bias_spec>(dfb_in2);
#endif
            for (std::uint32_t m = 0; m < M_block_tiles; m += epi_rows)
            {
                auto out_rows = llk::reserve_back<out_rows_spec>(dfb_out);
                for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                {
                    const auto in = llk::cols<chunk>(llk::rows<epi_rows>(partials, m), n0);
#ifdef FUSE_BIAS
                    auto y = llk::add<row_bcast>(in, llk::cols<chunk>(bias, n0), llk::reserve_back<EpiRing>());
#else
                    auto y = llk::copy<through_srca>(in, llk::reserve_back<EpiRing>());
#endif
                    auto z = activation(y);
                    llk::pack(z, llk::cols<chunk>(out_rows, n0));
                    llk::release(z);
                }
                llk::release(out_rows);
            }
#ifdef FUSE_BIAS
            llk::release(bias);
#endif
            llk::release(partials);

#else // FUSE_TERNARY
#ifdef FUSE_BIAS
            if (addcmul_one_pass && broadcast_ternary_b)
            {
                // s b bias, once per block, over the bias row in its own slot (and s b over the gate's when s != 1):
                // row 0 of each tile is what the Row broadcasts read. The slots are this kernel's until it pops them
                // (the reader writes them only after the pop).
                auto bias = llk::wait_front<bias_spec>(dfb_in2);
                auto gate = llk::wait_front<ternary_b_row_spec>(dfb_ternary_b);
                // Each thread names the slot by a pointer it has set up: the pack thread initialises only the
                // write side of a DFB and the unpack thread only the read side. Both are the slot's base here (one
                // row per DFB, never pushed by this kernel).
                constexpr bool on_pack = llk::current_thread == llk::Thread::Pack;
                const llk::Tensor<bias_spec> scaled_bias(on_pack ? llk::write_address(dfb_in2) : bias.address);
                const llk::Tensor<ternary_b_row_spec> scaled_gate(on_pack ? llk::write_address(dfb_ternary_b) : gate.address);
                const bool scaled = fused_ternary_scalar != fp32_one;
                for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                {
                    auto y = llk::mul(llk::cols<chunk>(gate, n0), llk::cols<chunk>(bias, n0), llk::reserve_back<ChunkRing>());
                    auto z = llk::vec_mul_scalar(y, fused_ternary_scalar);
                    llk::pack(z, llk::cols<chunk>(scaled_bias, n0));
                    llk::release(z);
                }
                if (scaled)
                {
                    for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                    {
                        auto y = llk::copy(llk::cols<chunk>(gate, n0), llk::reserve_back<ChunkRing>());
                        auto z = llk::vec_mul_scalar(y, fused_ternary_scalar);
                        llk::pack(z, llk::cols<chunk>(scaled_gate, n0));
                        llk::release(z);
                    }
                }
                // Pack -> unpack hand-off for the two rows: the partials' DFB holds exactly one block, so popping it
                // and pushing it back (pack side, after the packs above) leaves the block where it is and lets the
                // unpack side's next wait_front pass only once those packs are in L1.
                llk::release(llk::wait_front<interm_spec>(dfb_intermediate));
                llk::release(llk::reserve_back<interm_spec>(dfb_intermediate));
                auto partials = llk::wait_front<interm_spec>(dfb_intermediate);
                for (std::uint32_t m = 0; m < M_block_tiles; m++)
                {
                    auto residual = llk::wait_front<ternary_a_row_spec>(dfb_ternary_a);
                    auto out_row  = llk::reserve_back<out_row_spec>(dfb_out);
                    if (m < current_M)
                    {
                        for (std::uint32_t n0 = 0; n0 < current_N; n0 += chunk)
                        {
                            auto ab = llk::add<row_bcast>(llk::cols<chunk>(residual, n0), llk::cols<chunk>(scaled_bias, n0), llk::reserve_back<ChunkRing>());
                            auto y  = llk::mul<row_bcast_acc>(row_chunk(partials, m, n0), llk::cols<chunk>(scaled_gate, n0), ab);
                            llk::pack(y, llk::cols<chunk>(out_row, n0));
                            llk::release(y);
                        }
                    }
                    llk::release(out_row);
                    llk::release(residual);
                }
                llk::release(partials);
                llk::release(gate);
                llk::release(bias);
                continue;
            }
#endif
            // The intermediate is rewritten in place: its DFB holds exactly one block, so the pack side's write
            // pointer is the block the unpack side reads (1.0 packs there with pack_tile, no index).
            const llk::Tensor<interm_spec> in_place(llk::write_address(dfb_intermediate));
#ifdef FUSE_BIAS
            {
                auto bias     = llk::wait_front<bias_spec>(dfb_in2);
                auto partials = llk::wait_front<interm_spec>(dfb_intermediate);
                for (std::uint32_t m = 0; m < M_block_tiles; m++)
                {
                    for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                    {
                        auto y = llk::add<row_bcast>(row_chunk(partials, m, n0), llk::cols<chunk>(bias, n0), llk::reserve_back<ChunkRing>());
                        llk::pack(y, row_chunk(in_place, m, n0));
                        llk::release(y);
                    }
                }
                llk::release(bias);
                llk::release(partials);
                // Hand the rewritten block back to the unpack side.
                llk::release(llk::reserve_back<interm_spec>(dfb_intermediate));
            }
#endif
            {
                auto biased = llk::wait_front<interm_spec>(dfb_intermediate);
                if (broadcast_ternary_b)
                {
                    auto gate = llk::wait_front<ternary_b_row_spec>(dfb_ternary_b);
                    for (std::uint32_t m = 0; m < M_block_tiles; m++)
                    {
                        for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                        {
                            auto y = llk::mul<row_bcast>(row_chunk(biased, m, n0), llk::cols<chunk>(gate, n0), llk::reserve_back<ChunkRing>());
                            auto z = llk::vec_mul_scalar(y, fused_ternary_scalar);
                            llk::pack(z, row_chunk(in_place, m, n0));
                            llk::release(z);
                        }
                    }
                    llk::release(gate);
                }
                else
                {
                    for (std::uint32_t m = 0; m < M_block_tiles; m++)
                    {
                        auto gate = llk::wait_front<ternary_b_row_spec>(dfb_ternary_b);
                        for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                        {
                            auto y = llk::mul(row_chunk(biased, m, n0), llk::cols<chunk>(gate, n0), llk::reserve_back<ChunkRing>());
                            auto z = llk::vec_mul_scalar(y, fused_ternary_scalar);
                            llk::pack(z, row_chunk(in_place, m, n0));
                            llk::release(z);
                        }
                        llk::release(gate);
                    }
                }
                llk::release(biased);
                llk::release(llk::reserve_back<interm_spec>(dfb_intermediate));
            }
            {
                auto scaled = llk::wait_front<interm_spec>(dfb_intermediate);
                for (std::uint32_t m = 0; m < M_block_tiles; m++)
                {
                    auto residual = llk::wait_front<ternary_a_row_spec>(dfb_ternary_a);
                    auto out_row  = llk::reserve_back<out_row_spec>(dfb_out);
                    for (std::uint32_t n0 = 0; n0 < N_block_tiles; n0 += chunk)
                    {
                        auto y = llk::add(row_chunk(scaled, m, n0), llk::cols<chunk>(residual, n0), llk::reserve_back<ChunkRing>());
                        llk::pack(y, llk::cols<chunk>(out_row, n0));
                        llk::release(y);
                    }
                    llk::release(residual);
                    llk::release(out_row);
                }
                llk::release(scaled);
            }
#endif // FUSE_TERNARY
        }
    }
}
