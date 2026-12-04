// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Row-owning matmul (-PPLX matmul role), compute: for each full-K weight panel (Kt x pw) and each owned row,
// one matmul_block_k<row_mop> over all of K into DST (no partial sums, no L1 accumulation, no copy pass), then the
// epilogue and one pack straight into the output CB.
// SWIGLU: the panel's columns are gate/up tile pairs (minimal_matmul's fuse_swiglu weight layout); silu(gate) * up runs
// on the PACK thread's half of DST (minimal_matmul's matmul_blocks_swiglu technique, its swiglu_sfpu.hpp), so the SFPU
// overlaps the math thread's next row.
// Rows go through DST in groups of rt (rt x pw <= the DST half); a short last group re-inits the matmul.
// Partial rows (load balance): in EVERY panel, extra row j (x row nrows + j in the CB) covers panel columns [c0_j, c1_j)
// (so every core does the same work per panel: the weight multicast runs in lockstep).
// CTAs: Kt, pw, n_panels, swiglu, block_float_out, rt, NORM, inv_w (fp32 bits), eps (fp32 bits), norm fidelity,
// NDBG, SQF, MASK, RTREE.
// RTAs: nrows, n_ex, c0_0, c1_0, c0_1, c1_1
// NORM (-PPLX matmul: residual add + RMSNorm in the prologue): x is not read from DRAM. For each owned row the
// writer streams h (the residual) and d (the delta) in; here y = h + d (FPU, rounded once to bf16 = the residual
// dtype) goes to the writer (y is written back into the residual) and to a one-row y CB; y^2 (SFPU) -> sq CB; rstd =
// rsqrt(sum(y^2) / K + eps) (reduce + SFPU); x = y * rstd * gamma is packed straight into the resident x CB. The
// norm's FPU multiplies run at their own fidelity (NFID template, HiFi4 by default) while the matmul keeps the
// kernel's MATH_FIDELITY (LoFi): the LLK calls below are the compute API's, with the fidelity made explicit.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"

namespace nf {
// compute-API ops with an explicit math fidelity (the API takes the kernel-wide MATH_FIDELITY)
template <MathFidelity F>
ALWI void reduce_row_init(uint32_t icb, uint32_t scaler, uint32_t ocb) {
    UNPACK((llk_unpack_AB_reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(icb, scaler)));
    MATH((llk_math_reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, F>(icb, scaler)));
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(ocb)));
}
template <MathFidelity F>
ALWI void reduce_row_tile(uint32_t icb, uint32_t scaler, uint32_t itile, uint32_t idst) {
    MATH((llk_math_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, F>(icb, scaler, idst)));
    UNPACK((llk_unpack_AB_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW>(icb, scaler, itile, 0)));
}
template <MathFidelity F>
ALWI void mul_bcast_cols_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, F>(a, b, false)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
}
template <MathFidelity F>
ALWI void mul_bcast_cols(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t idst) {
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, DST_ACCUM_MODE, F,
                                  EltwiseBinaryReuseDestType::NONE>(a, b, idst, true)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ia, ib)));
}
template <MathFidelity F>
ALWI void mul_init(uint32_t a, uint32_t b) {
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, F>(a, b, false)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b, Transpose::None)));
}
template <MathFidelity F>
ALWI void mul_tiles(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t idst) {
    UNPACK((llk_unpack_AB(a, b, ia, ib)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, F,
                                  EltwiseBinaryReuseDestType::NONE>(a, b, idst, true)));
}
template <MathFidelity F>
ALWI void mul_dest_srcb_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, F,
                                       EltwiseBinaryReuseDestType::DEST_TO_SRCB>(icb, icb, false)));
}
template <MathFidelity F>
ALWI void mul_dest_srcb(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, F,
                                  EltwiseBinaryReuseDestType::DEST_TO_SRCB>(icb, icb, idst, true)));
}
}  // namespace nf

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t n_panels = get_compile_time_arg_val(2);
    constexpr bool swiglu = get_compile_time_arg_val(3) != 0;
    constexpr bool bfo = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t rt = get_compile_time_arg_val(5);
    constexpr bool NORM = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t inv_w = get_compile_time_arg_val(7);
    constexpr uint32_t eps = get_compile_time_arg_val(8);
    constexpr MathFidelity NFID = static_cast<MathFidelity>(get_compile_time_arg_val(9));
    // NDBG (probe): bit0 hoist the phase-1 inits out of the block loop, bit1 skip the gamma multiply (timing only),
    // bit2 skip the reduce (timing only), bit4 skip all of phase 3's math (pack DST garbage; timing only), bit6 skip phase 1's add + square, bit7 skip the square
    constexpr uint32_t NDBG = get_compile_time_arg_val(10);
    // SQF: 1 = y^2 on the FPU from the y row CB (phase 2), 0 = v1: y^2 on the SFPU from DST in phase 1
    constexpr bool SQF = get_compile_time_arg_val(11) != 0;
    // MASK: rstd *= token mask (per row 0/1, column 0 of c_6, one tile per owned row): padded rows of x become exact
    // zeros (the GDN conv relies on zero qkv rows between packed sequences)
    constexpr bool MASK = get_compile_time_arg_val(12) != 0;
    // RTREE (, bf16 DEST only): sum(y^2) accumulated in RS separate DST tiles (tile j -> slot j % RS) + an SFPU add
    // tree, instead of one Kt-long accumulation chain in bf16 DST (rstd row gain error std 2.5 %, bias +1.7 % ->
    // e2e 8x2048 mean cos -7e-4, /)
    // RTREE = 2 (RL1): each tile's row sum in its own DST slot, accumulated in fp32 in L1 by the packer (c_28, packer
    // L1 accumulation), then copied back to DST for eps + rsqrt: no bf16 accumulation chain at all
    constexpr bool RTREE = get_compile_time_arg_val(13) == 1 && !DST_ACCUM_MODE;
    constexpr bool RL1 = get_compile_time_arg_val(13) == 2 && !DST_ACCUM_MODE;
    constexpr uint32_t RS = RTREE ? (Kt >= 8 ? 8 : (Kt >= 4 ? 4 : (Kt >= 2 ? 2 : 1))) : 1;
    constexpr uint32_t pwo = swiglu ? pw / 2 : pw;
    constexpr uint32_t PT = Kt * pw;
    const uint32_t nrows = get_arg_val<uint32_t>(0);
    const uint32_t n_ex = get_arg_val<uint32_t>(1);
    const uint32_t ex_c0[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(4)};
    const uint32_t ex_c1[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(5)};

    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, out = tt::CBIndex::c_16;
    CircularBuffer cb_x(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_y(out);

    if constexpr (NORM) {
        constexpr uint32_t a_cb = tt::CBIndex::c_2, b_cb = tt::CBIndex::c_3, scaler_cb = tt::CBIndex::c_4,
                           gamma_cb = tt::CBIndex::c_5, yo_cb = tt::CBIndex::c_17, yr_cb = tt::CBIndex::c_24,
                           sq_cb = tt::CBIndex::c_25, rstd_cb = tt::CBIndex::c_26;
        constexpr uint32_t blk = DST_ACCUM_MODE ? 2 : 4;  // y and y^2 blocks share the DST half
        CircularBuffer cb_a(a_cb), cb_b(b_cb), cb_scaler(scaler_cb), cb_gamma(gamma_cb), cb_yo(yo_cb), cb_yr(yr_cb),
            cb_sq(sq_cb), cb_rstd(rstd_cb);
        compute_kernel_hw_startup(a_cb, b_cb, yr_cb);
        cb_scaler.wait_front(1);
        cb_gamma.wait_front(Kt);
        for (uint32_t r = 0; r < nrows; ++r) {
          if constexpr (SQF) {
            // y = h + d (FPU, 8 tiles per DST half) -> writer (yo) + row CB (yr); both bf16
            constexpr uint32_t b1 = DST_ACCUM_MODE ? 4 : 8;
            reconfig_data_format(a_cb, b_cb);
            pack_reconfig_data_format(yo_cb);
            add_init(a_cb, b_cb);
            for (uint32_t j0 = 0; j0 < Kt; j0 += b1) {
                cb_a.wait_front(b1);
                cb_b.wait_front(b1);
                cb_yo.reserve_back(b1);
                cb_yr.reserve_back(b1);
                tile_regs_acquire();
                for (uint32_t d = 0; d < b1; ++d) {
                    add_tiles(a_cb, b_cb, d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < b1; ++d) {
                    pack_tile(d, yo_cb);
                }
                for (uint32_t d = 0; d < b1; ++d) {
                    pack_tile(d, yr_cb);
                }
                tile_regs_release();
                cb_a.pop_front(b1);
                cb_b.pop_front(b1);
                cb_yo.push_back(b1);
                cb_yr.push_back(b1);
            }
            // y^2 (FPU eltwise, NFID) from the row CB -> sq
            cb_yr.wait_front(Kt);
            reconfig_data_format(yr_cb, yr_cb);
            nf::mul_init<NFID>(yr_cb, yr_cb);
            for (uint32_t j0 = 0; j0 < Kt; j0 += b1) {
                cb_sq.reserve_back(b1);
                tile_regs_acquire();
                for (uint32_t d = 0; d < b1; ++d) {
                    nf::mul_tiles<NFID>(yr_cb, yr_cb, j0 + d, j0 + d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < b1; ++d) {
                    pack_tile(d, sq_cb);
                }
                tile_regs_release();
                cb_sq.push_back(b1);
            }
          } else {
            // y = h + d (FPU) -> writer + row CB; y^2 (SFPU, from DST) -> sq (yo / yr / sq: all bf16, one pack format)
            reconfig_data_format(a_cb, b_cb);
            pack_reconfig_data_format(yo_cb);
            if constexpr (NDBG & 1) {
                add_init(a_cb, b_cb);
                mul_binary_tile_init();
            }
            for (uint32_t j0 = 0; j0 < Kt; j0 += blk) {
                cb_a.wait_front(blk);
                cb_b.wait_front(blk);
                cb_yo.reserve_back(blk);
                cb_yr.reserve_back(blk);
                cb_sq.reserve_back(blk);
                tile_regs_acquire();
                if constexpr (!(NDBG & 1)) {
                    add_init(a_cb, b_cb);
                }
                for (uint32_t d = 0; d < ((NDBG & 64) ? 0 : blk); ++d) {
                    add_tiles(a_cb, b_cb, d, d, d);
                }
                if constexpr (!(NDBG & 1)) {
                    mul_binary_tile_init();
                }
                for (uint32_t d = 0; d < ((NDBG & 192) ? 0 : blk); ++d) {
                    mul_binary_tile(d, d, blk + d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < blk; ++d) {
                    pack_tile(d, yo_cb);
                }
                for (uint32_t d = 0; d < blk; ++d) {
                    pack_tile(d, yr_cb);
                }
                for (uint32_t d = 0; d < blk; ++d) {
                    pack_tile(blk + d, sq_cb);
                }
                tile_regs_release();
                cb_a.pop_front(blk);
                cb_b.pop_front(blk);
                cb_yo.push_back(blk);
                cb_yr.push_back(blk);
                cb_sq.push_back(blk);
            }
          }
            // rstd = rsqrt(sum(y^2) / K + eps), column 0
            cb_sq.wait_front(Kt);
            reconfig_data_format(scaler_cb, sq_cb);  // REDUCE_ROW: scaler -> SrcA
            if constexpr (RL1) {
                constexpr uint32_t acc_cb = tt::CBIndex::c_28;
                constexpr uint32_t RB = Kt >= 8 ? 8 : Kt;
                CircularBuffer cb_acc(acc_cb);
                nf::reduce_row_init<NFID>(sq_cb, scaler_cb, acc_cb);
                pack_reconfig_data_format(acc_cb);
                cb_acc.reserve_back(1);
                for (uint32_t j0 = 0; j0 < Kt; j0 += RB) {
                    const uint32_t nb = (Kt - j0) < RB ? (Kt - j0) : RB;
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < nb; ++d) {
                        nf::reduce_row_tile<NFID>(sq_cb, scaler_cb, j0 + d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t d = 0; d < nb; ++d) {
                        if (j0 + d == 1) {
                            pack_reconfig_l1_acc(1);  // the first tile overwrites, the rest accumulate (fp32 in L1)
                        }
                        pack_tile<true>(d, acc_cb, 0);
                    }
                    tile_regs_release();
                }
                pack_reconfig_l1_acc(0);
                cb_acc.push_back(1);
                reduce_uninit();
                cb_acc.wait_front(1);
                reconfig_data_format_srca(scaler_cb, acc_cb);
                copy_init(acc_cb);
                tile_regs_acquire();
                copy_tile(acc_cb, 0, 0);
                cb_acc.pop_front(1);
            } else {
            nf::reduce_row_init<NFID>(sq_cb, scaler_cb, rstd_cb);
            tile_regs_acquire();
            for (uint32_t j = 0; j < ((NDBG & 4) ? 1 : Kt); ++j) {
                nf::reduce_row_tile<NFID>(sq_cb, scaler_cb, j, RTREE ? (j % RS) : 0);
            }
            reduce_uninit();
            if constexpr (RTREE && RS > 1) {
                add_binary_tile_init();
                for (uint32_t st = 1; st < RS; st *= 2) {
                    for (uint32_t i = 0; i < RS; i += 2 * st) {
                        add_binary_tile(i, i + st, i);
                    }
                }
            }
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_w);
            add_unary_tile(0, eps);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            cb_sq.pop_front(Kt);
            cb_rstd.reserve_back(1);
            pack_reconfig_data_format(rstd_cb);
            tile_regs_wait();
            pack_tile(0, rstd_cb);
            tile_regs_release();
            cb_rstd.push_back(1);
            constexpr uint32_t rs_cb = MASK ? tt::CBIndex::c_27 : rstd_cb;
            CircularBuffer cb_rs(rs_cb);
            if constexpr (MASK) {
                constexpr uint32_t m_cb = tt::CBIndex::c_6;
                CircularBuffer cb_m(m_cb);
                cb_rstd.wait_front(1);
                cb_m.wait_front(1);
                cb_rs.reserve_back(1);
                reconfig_data_format(rstd_cb, m_cb);
                nf::mul_init<NFID>(rstd_cb, m_cb);
                tile_regs_acquire();
                nf::mul_tiles<NFID>(rstd_cb, m_cb, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, rs_cb);
                tile_regs_release();
                cb_rs.push_back(1);
                cb_rstd.pop_front(1);
                cb_m.pop_front(1);
            }
            // x = (y * rstd) * gamma -> the resident x CB (the matmul's in0)
            cb_rs.wait_front(1);
            cb_yr.wait_front(Kt);
            pack_reconfig_data_format(in0);
            constexpr uint32_t b3 = SQF ? (DST_ACCUM_MODE ? 4 : 8) : blk;
            for (uint32_t j0 = 0; j0 < Kt; j0 += b3) {
                cb_x.reserve_back(b3);
                tile_regs_acquire();
                if constexpr (!(NDBG & 16)) {
                reconfig_data_format(yr_cb, rs_cb);
                nf::mul_bcast_cols_init<NFID>(yr_cb, rs_cb);
                for (uint32_t d = 0; d < b3; ++d) {
                    nf::mul_bcast_cols<NFID>(yr_cb, rs_cb, j0 + d, 0, d);
                }
                if constexpr (!(NDBG & 2)) {
                reconfig_data_format_srca(gamma_cb);
                nf::mul_dest_srcb_init<NFID>(gamma_cb);
                for (uint32_t d = 0; d < b3; ++d) {
                    nf::mul_dest_srcb<NFID>(gamma_cb, j0 + d, d);
                }
                }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < b3; ++d) {
                    pack_tile(d, in0);
                }
                tile_regs_release();
                cb_x.push_back(b3);
            }
            cb_rs.pop_front(1);
            cb_yr.pop_front(Kt);
        }
        // back to the matmul configuration (compute_kernel_hw_startup<Reverse>(in0, in1, out): SrcA = w, SrcB = x)
        reconfig_data_format(in1, in0);
        pack_reconfig_data_format(out);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    }
    matmul_block_init<true>(in0, in1, false, pw, rt, Kt);
    if constexpr (swiglu) {
        PACK((minimal_matmul_swiglu_tile_init()));
    }
    auto do_rows = [&](uint32_t r, uint32_t h, uint32_t c0, uint32_t ct) {
        tile_regs_acquire();
        matmul_block_k<true>(in0, in1, r * Kt, c0, 0, false, ct, h, Kt, Kt, pw);
        tile_regs_commit();
        if constexpr (swiglu) {
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG,
                semaphore::t6_sem(semaphore::MATH_PACK),
                p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            for (uint32_t i = 0; i < h * ct; i += 2) {
                PACK((minimal_matmul_swiglu_tile<bfo>(i, i + 1, i)));
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            // one tile per reservation: partial rows push 1-2 tiles, so multi-tile reservations could straddle the CB end
            for (uint32_t i = 0; i < h; ++i) {
                for (uint32_t w = 0; w < ct; w += 2) {
                    cb_y.reserve_back(1);
                    pack_tile(i * ct + w, out);
                    cb_y.push_back(1);
                }
            }
        } else {
            tile_regs_wait();
            for (uint32_t i = 0; i < h * ct; ++i) {
                cb_y.reserve_back(1);
                pack_tile(i, out);
                cb_y.push_back(1);
            }
        }
        tile_regs_release();
    };
    for (uint32_t p = 0; p < n_panels; ++p) {
        cb_w.wait_front(PT);
        for (uint32_t r = 0; r < nrows; r += rt) {
            const uint32_t h = (nrows - r) < rt ? (nrows - r) : rt;
            if (p == 0) {
                cb_x.wait_front((r + h) * Kt);  // x rows arrive one at a time (reader); all resident after panel 0
            }
            if (h != rt) {
                matmul_block_init<true>(in0, in1, false, pw, h, Kt);
            }
            do_rows(r, h, 0, pw);
            if (h != rt) {
                matmul_block_init<true>(in0, in1, false, pw, rt, Kt);
            }
        }
        for (uint32_t j = 0; j < n_ex; ++j) {
            const uint32_t ct = ex_c1[j] - ex_c0[j];
            cb_x.wait_front((nrows + j + 1) * Kt);
            matmul_block_init<true>(in0, in1, false, ct, 1, Kt);
            do_rows(nrows + j, 1, ex_c0[j], ct);
        }
        if (n_ex > 0) {
            matmul_block_init<true>(in0, in1, false, pw, rt, Kt);
        }
        cb_w.pop_front(PT);
    }
}
