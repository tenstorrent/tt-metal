// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn's layernorm compute kernel (normalization/layernorm/device/kernels/compute/layernorm.cpp) on LLK 2.0, as an
// overlay drop-in: the same compile-time args, runtime args, defines and dataflow buffers as the 1.0 file, which the
// variants this file does not cover #include (below). One body for all three threads; no LLK 1.0 call, no init /
// uninit / reconfig (R-05), no tile_regs_*.
//
// Covered: FUSE_GAMMA and FUSE_BETA, a 16-bit Dest, no FUSE_PRE_ADD / RMSNORM / TILIZE_IN / UNTILIZE_OUT / fused
// activation, and (static_asserts) the row fitting one block (Wt <= block_size), W a whole number of tiles, a kernel
// built with APPROX (bert_tiny's one variant: W 128, Wt 4, block_size 8, HiFi4, approx).
//
// Flow, per tile row (the 1.0 kernel's NCHt loop; every step one Dest ring section, packed whole, R-06 / R-08):
//   x    = wait_front(in)                               the reader's block of block_size pages, Wt of them data
//   ex   = reduce<Sum>(x, scaler) * (1/W)               E[x]          -> ex      (1.0: row_wise_mean)
//   xmm  = x - ex  (column broadcast)                   pop in, ex    -> xmm     (kept until the end of the row)
//   xmm2 = xmm * xmm                                                  -> xmm2
//   ex2  = reduce<Sum>(xmm2, scaler) * (1/W)            Var[x]        -> ex2     pop xmm2
//   ex2pe = rsqrt(ex2 + eps)                            approx rsqrt  -> ex2pe   pop ex2
//   fusion = xmm * ex2pe  (column broadcast)                          -> fusion
//   fusion = fusion * gamma  (row broadcast)            pop fusion    -> fusion
//   out    = fusion + beta   (row broadcast)            pop fusion    -> out
//   pop ex2pe, xmm
// At the end: pop scaler, eps, and (if this core had a row) gamma and beta, as 1.0.
//
// Same arithmetic as 1.0, op for op (R-02, R-03):
//   - The two means: 1.0's reduce_tile<SUM, REDUCE_ROW> per tile into one Dest tile, then mul_unary_tile(1/W). On
//     Blackhole that reduce is MVMUL (data in SrcB, the transposed scaler in SrcA, each tile's fidelity phases
//     outside its faces): here reduce<{.kind = Sum, .by_product = true}>, the product plan, over the row's Wt tiles,
//     then vec_mul_scalar with the same FP32 bits of 1/W.
//   - x - E[x], xmm * ex2pe: sub_tiles_bcast / mul_tiles_bcast COL -> sub / mul with Broadcast::Col (mul in HiFi4).
//   - (x - E[x])^2: 1.0's FPU square (mul_tiles of the tile with itself) -> mul(xmm, xmm).
//   - rsqrt(Var + eps): add_tiles then rsqrt_tile<RsqrtMode::Default> in a kernel built with APPROX, i.e. 1.0's
//     SQRT_10-bits reciprocal body -> add, then vec_rsqrt<.form = Fast> (the same body, llk_lib/vec/rsqrt.h).
//   - gamma, beta: mul / add bcast ROW -> mul / add with Broadcast::Row.
//
// Dataflow buffers (R-12). The ones a DM kernel touches keep 1.0's traffic exactly: in (the reader pushes one block of
// block_size pages per row; popped once per row), out (one block pushed per row, the pages past Wt pushed unwritten,
// as 1.0: the writer reads Wt of them), scaler and eps (waited once, popped at the end), gamma and beta (one block,
// pushed on the first row, waited per row, popped once at the end, only if NCHt > 0). The intermediates (ex, xmm,
// xmm2, ex2, ex2pe, fusion) are this kernel's own; it keeps all of them with 1.0's page counts per row (block_size
// pages for the row-sized ones, data in the first Wt), so the host's buffer sizes are unchanged.
//
// Deliberate differences from 1.0 (none in the outputs):
//   - Waits: the scaler and eps are waited once before the first row (1.0: eps there, the scaler inside each mean).
//   - The intermediates' pages past Wt are pushed unwritten (1.0 does the same); the order of the internal pops of
//     ex2pe and xmm at the end of a row is the same as 1.0's.
//   - Dest columns other than the reduce's column 0 hold 0 after a mean (1.0 leaves the rest of its MVMUL product);
//     only column 0 is read by the column broadcasts that follow.

#if defined(FUSE_GAMMA) && defined(FUSE_BETA) && !defined(FUSE_PRE_ADD) && !defined(RMSNORM) && !defined(TILIZE_IN) && \
    !defined(UNTILIZE_OUT) && !defined(SFPU_OP_INIT_ACTIVATION) && defined(LLK2_JIT_DEST_FP32) && (LLK2_JIT_DEST_FP32 == 0)

#include <cstdint>

#include "api/compute/common.h"  // get_arg_val (kernel_args.h's dependency); no 1.0 compute API call in this file
#include "experimental/kernel_args.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/llk2_kernel_args.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"
#include "ttnn/operations/normalization/layernorm/device/kernels/layernorm_scaler_tiles.h"

namespace {

using namespace llk;

constexpr std::uint32_t Wt = get_arg(args::Wt);
constexpr std::uint32_t block_size = get_arg(args::block_size);
constexpr std::uint32_t W = get_arg(args::W);
constexpr std::uint32_t tile_width = get_arg(args::tile_width);
static_assert(get_arg(args::do_gamma) == 1 && get_arg(args::do_beta) == 1, "LLK 2.0 layernorm: gamma and beta");
static_assert(get_arg(args::fp32_dest_acc_en) == 0, "LLK 2.0 layernorm: a 16-bit Dest");
static_assert(get_arg(args::float32_reduction) == 0, "LLK 2.0 layernorm: no FP32 reduction");
static_assert(Wt >= 1 && Wt <= block_size, "LLK 2.0 layernorm: the row is one block (Wt <= block_size)");
static_assert(tile_width == default_tile_dim && W == Wt * tile_width, "LLK 2.0 layernorm: W a whole number of 32-wide tiles (one scaler tile)");
static_assert(norm::layernorm::reduce_scaler_tile_count(W, tile_width) == 1, "LLK 2.0 layernorm: one scaler tile");
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK)
// APPROX exists on math and pack only (chlkc_descriptors.h); the rsqrt form below assumes it.
static_assert(APPROX, "LLK 2.0 layernorm: built with APPROX (vec_rsqrt's Fast form is 1.0's approximate rsqrt)");
#endif

constexpr std::uint32_t T = default_tile_dim;

// One block of the reader's pages (block_size tiles of one tile row), of which the first Wt are the row.
constexpr const auto& in_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::in)>;
constexpr const auto& xmm_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::xmm)>;
constexpr const auto& xmm2_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::xmm2)>;
constexpr const auto& fusion_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::fusion)>;
constexpr const auto& out_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::out)>;
constexpr const auto& gamma_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::gamma)>;
constexpr const auto& beta_spec = l1_spec<T, block_size * T, LLK2_CB_ID_FORMAT(dfb::beta)>;
// One tile each.
constexpr const auto& scaler_spec = l1_spec<T, T, LLK2_CB_ID_FORMAT(dfb::scaler)>;
constexpr const auto& eps_spec = l1_spec<T, T, LLK2_CB_ID_FORMAT(dfb::eps)>;
constexpr const auto& ex_spec = l1_spec<T, T, LLK2_CB_ID_FORMAT(dfb::ex)>;
constexpr const auto& ex2_spec = l1_spec<T, T, LLK2_CB_ID_FORMAT(dfb::ex2)>;
constexpr const auto& ex2pe_spec = l1_spec<T, T, LLK2_CB_ID_FORMAT(dfb::ex2pe)>;

// Dest: one tile (the means, rsqrt) or one row of Wt tiles, views of the kernel's one ring.
using TileRing = DestRing<dst_spec<T, T, kernel_dest_format>>;
using RowRing = DestRing<dst_spec<T, Wt * T, kernel_dest_format>>;

// 1.0's reduce_tile<SUM, REDUCE_ROW>: MVMUL on Blackhole (resolver/reduce.h, .by_product).
constexpr reduce_modifiers row_sum{.kind = ReduceKind::Sum, .by_product = true};
// rsqrt_tile<RsqrtMode::Default> in a kernel built with APPROX.
constexpr vec_modifiers approx{.form = VecForm::Fast};
constexpr sub_modifiers col_bcast_sub{.bcast = Broadcast::Col};
constexpr mul_modifiers col_bcast_mul{.bcast = Broadcast::Col};
constexpr mul_modifiers row_bcast_mul{.bcast = Broadcast::Row};
constexpr add_modifiers row_bcast_add{.bcast = Broadcast::Row};

// 1.0's row_wise_mean scale: the FP32 bits of 1 / W.
constexpr std::uint32_t inv_w_bits = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(W));

/// The row's mean, E[row] = (row sum) * (1/W), into one tile of `dst` (pushed).
template <const auto& OutSpec, class Row, class Scaler, class Buffer>
inline __attribute__((always_inline)) void row_mean(const Row& row, const Scaler& scaler, Buffer& dst) {
    const auto m = vec_mul_scalar(reduce<row_sum>(row, scaler, reserve_back<TileRing>()), inv_w_bits);
    release(pack(m, reserve_back<OutSpec>(dst)));
    release(m);
}

/// Packs the Dest row y into the first Wt pages of a block of `buffer`, pushes the whole block (pages past Wt
/// unwritten, as 1.0) and frees y's Dest section.
template <const auto& BlockSpec, class Y, class Buffer>
inline __attribute__((always_inline)) void pack_row(const Y& y, Buffer& buffer) {
    const auto slot = reserve_back<BlockSpec>(buffer);
    pack(y, cols<Wt>(slot, 0));
    release(slot);
    release(y);
}

}  // namespace

void kernel_main() {
    const std::uint32_t NCHt = get_arg(args::NCHt);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    DataflowBuffer scaler_in(dfb::scaler);
    DataflowBuffer eps_in(dfb::eps);
    DataflowBuffer gamma_in(dfb::gamma);
    DataflowBuffer beta_in(dfb::beta);
    DataflowBuffer ex(dfb::ex);
    DataflowBuffer xmm(dfb::xmm);
    DataflowBuffer xmm2(dfb::xmm2);
    DataflowBuffer ex2(dfb::ex2);
    DataflowBuffer ex2pe(dfb::ex2pe);
    DataflowBuffer fusion(dfb::fusion);

    // Generated once by the reader; kept for every row and popped at the end.
    const auto scaler = peek_front<scaler_spec>(scaler_in);
    const auto eps = peek_front<eps_spec>(eps_in);

    for (std::uint32_t ncht = 0; ncht < NCHt; ncht++) {
        // E[x]; then x - E[x] (pops the block of x and the mean).
        const auto x = wait_front<in_spec>(in);
        row_mean<ex_spec>(cols<Wt>(x, 0), scaler, ex);
        {
            const auto mean = wait_front<ex_spec>(ex);
            const auto d = sub<col_bcast_sub>(cols<Wt>(x, 0), mean, reserve_back<RowRing>());
            release(mean);
            release(x);
            pack_row<xmm_spec>(d, xmm);
        }

        // xmm stays until the end of the row: the square and the normalization read it.
        const auto xm = peek_front<xmm_spec>(xmm);
        const auto xm_row = cols<Wt>(xm, 0);
        pack_row<xmm2_spec>(mul(xm_row, xm_row, reserve_back<RowRing>()), xmm2);

        // Var[x] = E[(x - E[x])^2].
        {
            const auto sq = wait_front<xmm2_spec>(xmm2);
            row_mean<ex2_spec>(cols<Wt>(sq, 0), scaler, ex2);
            release(sq);
        }

        // 1 / sqrt(Var[x] + eps).
        {
            const auto var = wait_front<ex2_spec>(ex2);
            const auto r = vec_rsqrt<approx>(add(var, eps, reserve_back<TileRing>()));
            release(var);
            release(pack(r, reserve_back<ex2pe_spec>(ex2pe)));
            release(r);
        }

        // (x - E[x]) / sqrt(Var[x] + eps) * gamma + beta, through fusion as 1.0.
        const auto rs = wait_front<ex2pe_spec>(ex2pe);
        pack_row<fusion_spec>(mul<col_bcast_mul>(xm_row, rs, reserve_back<RowRing>()), fusion);
        {
            const auto gamma = peek_front<gamma_spec>(gamma_in);
            const auto f = wait_front<fusion_spec>(fusion);
            const auto y = mul<row_bcast_mul>(cols<Wt>(f, 0), cols<Wt>(gamma, 0), reserve_back<RowRing>());
            release(f);
            pack_row<fusion_spec>(y, fusion);
        }
        {
            const auto beta = peek_front<beta_spec>(beta_in);
            const auto f = wait_front<fusion_spec>(fusion);
            const auto y = add<row_bcast_add>(cols<Wt>(f, 0), cols<Wt>(beta, 0), reserve_back<RowRing>());
            release(f);
            pack_row<out_spec>(y, out);
        }
        release(rs);
        pop_front<xmm_spec>(xmm);
    }

    pop_front<scaler_spec>(scaler_in);
    pop_front<eps_spec>(eps_in);
    // The reader pushes gamma and beta on its first row only.
    if (NCHt > 0) {
        pop_front<gamma_spec>(gamma_in);
        pop_front<beta_spec>(beta_in);
    }
}

#else
// Not ported: every other variant runs the LLK 1.0 kernel.
#include "ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm.cpp"
#endif
