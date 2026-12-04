// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 expert-parallel routed experts (expert_kernel.py), compute. Each core runs its own units (expert, up to
// EX_MTMAX row tiles) start to end, no cross-core rounds. Per unit:
//   tilize the unit's x tile-rows (bf16) into cb_x;
//   per hidden block j (EX_NB hidden tiles): for each row tile m and pair of hidden tiles, one matmul_block_k over
//     the EX_DT k tiles into dest [gate h, up h, gate h+1, up h+1] (fp32 dest, HiFi4), then on the PACK thread the
//     SwiGLU-OAI (clamp 7, alpha 1.702, up + 1; the op's precise-mode SFPU function) in dest and pack bf16 hidden
//     tiles; then the down matmul of the block's hidden tiles into the fp32 partials (packer L1 accumulation over j);
//   the partials (fp32, unpacked straight to dest) packed untilized to bf16 rows for the writer.
// Precision: x, hidden bf16; gate / up / down accumulate in fp32 (dest, then fp32 L1 partials); HiFi4.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"
#include "dest_zero.hpp"
#if defined(TRISC_PACK) || defined(TRISC_MATH)
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_gpt/device/kernels/swiglu_sfpu.h"

// EX_ACTFN 1 / 2: the same SwiGLU-OAI (clamp 7, alpha 1.702, up + 1) with fewer SFPU instructions: clamps by
// min / max instead of predicated moves, the gate also clamped below at -50 so exp(-alpha gate) <= e^85.1 stays finite
// and the exp needs no overflow / underflow guards (below -50 the output is ~1e-36 instead of 0), the exp constants
// log2(e) and -ln2_hi from programmable registers. 1: the same fp32 exp (Juffa) and reciprocal (2 Newton steps) as the
// op, so the same values; 2: the exp_21f exp (fewer instructions, ~2^-21 relative error).
namespace ckernel::sfpu {
template <int ITERATIONS, int MODE>
inline void calculate_swiglu_oai_lean(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];
        gate = sfpi::clamp(gate, -50.0f, 7.0f);
        up = sfpi::clamp(up, -7.0f, 7.0f);
        up = up + 1.0f;
        const sfpi::vFloat neg_x = gate * -1.702f;  // -(alpha * gate), exactly
        sfpi::vFloat e;
        if constexpr (MODE == 1) {
            e = _sfpu_exp_fp32_accurate_<true /*unsafe*/>(
                neg_x, sfpi::vConstFloatPrgm1, sfpi::vConstFloatPrgm2, EXP_FP32_P0, EXP_FP32_P1);
        } else {
            e = _sfpu_exp_21f_bf16_unsafe_<true>(neg_x);
        }
        const sfpi::vFloat sig = sfpu_reciprocal_iter<2>(1.0f + e);
        const sfpi::vFloat glu = gate * sig;
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = up * glu;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu

FORCE_INLINE void swiglu_act_init() {
    ckernel::llk_math_eltwise_binary_sfpu_swiglu_init();
#if EX_ACTFN
    sfpi::vConstFloatPrgm1 = ckernel::sfpu::EXP_FP32_LOG2E;
    sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_FP32_NEG_LN2_HI;
#endif
}

FORCE_INLINE void swiglu_act(uint32_t gate, uint32_t up, uint32_t out) {
#if EX_ACTFN && (EX_OVL & 1) && defined(TRISC_PACK) && !EX_ACTMATH
    // a54 OVL bit 1: the LLK's SFPU start (_llk_math_eltwise_sfpu_start_) holds the SFPU until the FPU is idle
    // (STALLWAIT STALL_SFPU on MATH); issued from the pack thread while the math thread streams the next acquire's
    // matmul into the other dest half, the SwiGLU then waits for that matmul to end. The section's data are complete
    // once math posted MATH_PACK (its post waits for the FPU), so wait on that semaphore instead. Same instructions
    // on the same values (bit-identical).
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_SEMWAIT(p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
#pragma GCC unroll 0
    for (int face = 0; face < 4; face++) {
        ckernel::sfpu::calculate_swiglu_oai_lean<8, EX_ACTFN>(gate, up, out);
        ckernel::math::inc_dst_addr<8>();
        ckernel::math::inc_dst_addr<8>();
    }
    ckernel::math::clear_dst_reg_addr();
#elif EX_ACTFN
    SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_swiglu_oai_lean, (8, EX_ACTFN), gate, up, out,
                     ckernel::VectorMode::RC);
#else
    ckernel::llk_math_eltwise_binary_sfpu_swiglu<true>(gate, up, out);
#endif
}
#endif

namespace {

constexpr uint32_t cb_xrm = get_compile_time_arg_val(0);
constexpr uint32_t cb_gu = get_compile_time_arg_val(1);
constexpr uint32_t cb_dn = get_compile_time_arg_val(2);
constexpr uint32_t cb_x = get_compile_time_arg_val(3);
constexpr uint32_t cb_h = get_compile_time_arg_val(4);
constexpr uint32_t cb_part = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t cb_plan = get_compile_time_arg_val(7);

constexpr uint32_t DT = EX_DT;   // d tiles (gate / up k, down n)
constexpr uint32_t NB = EX_NB;   // hidden tiles per block
constexpr uint32_t GU_W = 2 * NB;  // gate / up block width in tiles
constexpr uint32_t GU_TILES = DT * GU_W;
constexpr uint32_t DN_TILES = NB * DT;
constexpr uint32_t X_MAX = EX_MTMAX * DT;
constexpr uint32_t H_MAX = EX_MTMAX * NB;
constexpr uint32_t P_MAX = EX_MTMAX * DT;
constexpr uint32_t DN_CT = 4;  // down output tiles per dest acquire (fp32 half-sync dest: 4 tiles)

#if EX_DIAG & 2  // diagnostic: no matmuls / activation (data movement and packing only)
#define EX_MM(...)
#define EX_ACT 0
#else
#define EX_MM(...) matmul_block_k<EX_ROWMOP != 0>(__VA_ARGS__)
#define EX_ACT !EX_NOACT
#endif

FORCE_INLINE void drain_packer() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK)); }

// broadcast a value read by UNPACK to MATH and PACK
FORCE_INLINE uint32_t share(uint32_t v) {
    UNPACK(({
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return v;
}

// tile_regs_commit for the matmul acquires. a54 OVL bit 2: the LLK's commit waits for the SFPU to be idle twice (the
// MATH_PACK post on MATH | WAIT_SFPU, the dest flip's SETC16 on MATH | SFPU1), i.e. for the pack thread's SwiGLU on
// the other dest half: the math thread then stalls at every gate / up commit until that SwiGLU ends. The math thread
// issues no SFPU work here (EX_ACTMATH 0) and the dest offset written is the math thread's own (thread config, the
// pack thread sets its own before its SFPU work), so wait for the FPU only. Same operations (bit-identical).
FORCE_INLINE void mm_commit() {
#if (EX_OVL & 2) && !EX_ACTMATH
    MATH(({
        ckernel::t6_semaphore_post<p_stall::MATH>(semaphore::MATH_PACK);
        math_sync_tile_dst_index = 0;
        ckernel::update_dest_offset_id();
        const uint32_t base = ckernel::get_dest_buffer_base();
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, base);
    }));
#else
    tile_regs_commit();
#endif
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_gu, cb_h);
    dest_zero_all();  // dest accumulates from the first acquire: no earlier kernel's values (dest_zero.hpp)
#if EX_ACTMATH  // the activation on the math thread (after each gate / up matmul) instead of the pack thread
    MATH((swiglu_act_init()));
#else
    PACK((swiglu_act_init()));
#endif

    CircularBuffer cbxrm(cb_xrm), cbgu(cb_gu), cbdn(cb_dn), cbx(cb_x), cbh(cb_h), cbpart(cb_part), cbout(cb_out),
        cbplan(cb_plan);
    cbplan.wait_front(1);
    uint32_t plan_l1 = 0;
    uint32_t units = 0;
    UNPACK(({
        asm volatile("fence" ::: "memory");  // Blackhole L1 cache invalidate (as invalidate_l1_cache): the plan page was written by the reader (another RISC): no stale cached lines
        plan_l1 = get_local_cb_interface(cb_plan).fifo_rd_ptr << 4;
        units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1)[0];
    }));
    units = share(units);

    for (uint32_t u = 0; u < units; ++u) {
        uint32_t mt = 0;
        UNPACK(({ mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1)[1 + u * 4 + 2]; }));
        mt = share(mt);

        // ---- tilize x (bf16 rows -> bf16 tiles)
        reconfig_data_format_srca(cb_xrm);
        pack_reconfig_data_format(cb_x);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tilize_init(cb_xrm, DT, cb_x);
        cbx.reserve_back(X_MAX);
        for (uint32_t m = 0; m < mt; ++m) {
            cbxrm.wait_front(DT);
            tilize_block(cb_xrm, DT, cb_x, 0, m * DT);
            cbxrm.pop_front(DT);
        }
        tilize_uninit(cb_xrm, cb_x);
        cbx.push_back(X_MAX);
        cbx.wait_front(X_MAX);

        cbpart.reserve_back(P_MAX);
#if EX_IL == 3
        // a35 PAIR: hidden blocks in pairs: gate / up + SwiGLU of blocks j and j + 1 (cb_h holds both), then one down
        // pass over both (K = 2 NB per dest acquire: half the partials' fp32 L1-accumulation packs and down acquires).
        // The pair's two blocks sit at the front of cb_h / cb_dn unwrapped (both rings hold exactly two blocks and
        // are consumed in pairs; EX_J even, wbuf 2). Down sums in another fp32 order (dest over 8 tiles, then L1).
        static_assert(EX_J % 2 == 0, "PAIR needs an even number of hidden blocks");
        for (uint32_t j = 0; j < EX_J; j += 2) {
            reconfig_data_format(cb_gu, cb_x);
            pack_reconfig_data_format(cb_h);
            PACK((llk_pack_reconfig_l1_acc(0)));
            matmul_block_init<EX_ROWMOP != 0>(cb_x, cb_gu, 0, 4, 1, DT);
            for (uint32_t b = 0; b < 2; ++b) {
                cbgu.wait_front(GU_TILES);
                cbh.reserve_back(H_MAX);
                for (uint32_t m = 0; m < mt; ++m) {
                    for (uint32_t s = 0; s < NB / 2; ++s) {
                        tile_regs_acquire();
                        EX_MM(cb_x, cb_gu, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_W);
                        mm_commit();
                        tile_regs_wait();
#if EX_ACT
                        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                        PACK((swiglu_act(0, 1, 0)));
                        PACK((swiglu_act(2, 3, 2)));
                        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
                        pack_tile<true>(0, cb_h, m * NB + 2 * s);
                        pack_tile<true>(2, cb_h, m * NB + 2 * s + 1);
                        tile_regs_release();
                    }
                }
                cbh.push_back(H_MAX);
                cbgu.pop_front(GU_TILES);
            }
            cbh.wait_front(2 * H_MAX);
            cbdn.wait_front(2 * DN_TILES);
            drain_packer();  // the hidden packs land before L1 accumulation is turned on
            reconfig_data_format(cb_dn, cb_h);
            pack_reconfig_data_format(cb_part);
            PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
            matmul_block_init<EX_ROWMOP != 0>(cb_h, cb_dn, 0, DN_CT, 1, NB);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t c = 0; c < DT; c += DN_CT) {
                    tile_regs_acquire();
                    EX_MM(cb_h, cb_dn, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
                    EX_MM(cb_h, cb_dn, H_MAX + m * NB, DN_TILES + c, 0, 0, DN_CT, 1, NB, NB, DT);
                    mm_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DN_CT; ++i) {
                        pack_tile<true>(i, cb_part, m * DT + c + i);
                    }
                    tile_regs_release();
                }
            }
            drain_packer();  // the next pair's accumulating packs must not overtake these
            cbh.pop_front(2 * H_MAX);
            cbdn.pop_front(2 * DN_TILES);
        }
#elif EX_IL == 2
        // a35 IL2: the gate / up of block j + 1 and the down of block j alternate per dest acquire (row tile m: gate /
        // up acquire s, down acquire s, ...), so the pack thread's SwiGLU of one acquire runs while the math thread
        // does the next acquire's down matmul. Both matmuls are ct 4 x rt 1 on bf16 operands into the fp32 dest: one
        // matmul init, no unpack / math reconfiguration between them (the unpacker's kt_dim GPR is used only for
        // rt > ct). Only the packer switches (hidden: bf16, no accumulation; partials: fp32, L1 accumulation for j >
        // 0), on the pack thread after its own packs drained. Same operations and order per output as EX_IL 0.
        uint32_t pk = 0xFFFFFFFFu;  // the packer's current target: 0 hidden, 1 + acc partials (same on all threads)
        auto pack_to_h = [&]() {
            if (pk != 0) {
                drain_packer();
                pack_reconfig_data_format(cb_h);
                PACK((llk_pack_reconfig_l1_acc(0)));
                pk = 0;
            }
        };
        auto pack_to_part = [&](uint32_t j) {
            const uint32_t want = j == 0 ? 1 : 2;
            if (pk != want) {
                drain_packer();
                pack_reconfig_data_format(cb_part);
                PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
                pk = want;
            }
        };
        auto gu_acq = [&](uint32_t m, uint32_t s) {
            tile_regs_acquire();
            EX_MM(cb_x, cb_gu, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_W);
            mm_commit();
            tile_regs_wait();
#if EX_ACT
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            PACK((swiglu_act(0, 1, 0)));
            PACK((swiglu_act(2, 3, 2)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
            pack_tile<true>(0, cb_h, m * NB + 2 * s);
            pack_tile<true>(2, cb_h, m * NB + 2 * s + 1);
            tile_regs_release();
        };
        auto dn_acq = [&](uint32_t m, uint32_t c) {
            tile_regs_acquire();
            EX_MM(cb_h, cb_dn, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
            mm_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DN_CT; ++i) {
                pack_tile<true>(i, cb_part, m * DT + c + i);
            }
            tile_regs_release();
        };
        reconfig_data_format(cb_gu, cb_x);
        matmul_block_init<EX_ROWMOP != 0>(cb_x, cb_gu, 0, 4, 1, DT);
        cbgu.wait_front(GU_TILES);
        cbh.reserve_back(H_MAX);
        pack_to_h();
        for (uint32_t m = 0; m < mt; ++m) {
            for (uint32_t s = 0; s < NB / 2; ++s) {
                gu_acq(m, s);
            }
        }
        cbh.push_back(H_MAX);
        cbgu.pop_front(GU_TILES);
        constexpr uint32_t GU_ACQ = NB / 2, DN_ACQ = DT / DN_CT;
        constexpr uint32_t STEPS = GU_ACQ > DN_ACQ ? GU_ACQ : DN_ACQ;
        for (uint32_t j = 0; j < EX_J; ++j) {
            const bool next = j + 1 < EX_J;
            cbdn.wait_front(DN_TILES);
            cbh.wait_front(H_MAX);
            if (next) {
                cbgu.wait_front(GU_TILES);
                cbh.reserve_back(H_MAX);
            }
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t q = 0; q < STEPS; ++q) {
                    if (next && q < GU_ACQ) {
                        pack_to_h();
                        gu_acq(m, q);
                    }
                    if (q < DN_ACQ) {
                        pack_to_part(j);
                        dn_acq(m, q * DN_CT);
                    }
                }
            }
            drain_packer();  // the partials' accumulating packs land before the next block's
            if (next) {
                cbh.push_back(H_MAX);
                cbgu.pop_front(GU_TILES);
            }
            cbh.pop_front(H_MAX);
            cbdn.pop_front(DN_TILES);
        }
#elif EX_IL
        // Interleaved: per row tile, gate / up of block j + 1 (SwiGLU on the pack thread) then the down of block j
        // (math only), so the pack thread's SFPU work overlaps matmuls. cb_h holds two blocks.
        auto gate_up = [&](uint32_t m) {
            drain_packer();
            reconfig_data_format(cb_gu, cb_x);
            pack_reconfig_data_format(cb_h);
            PACK((llk_pack_reconfig_l1_acc(0)));
            matmul_block_init<EX_ROWMOP != 0>(cb_x, cb_gu, 0, 4, 1, DT);
            for (uint32_t s = 0; s < NB / 2; ++s) {
                tile_regs_acquire();
                EX_MM(cb_x, cb_gu, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_W);
#if EX_ACT && EX_ACTMATH
                MATH((swiglu_act(0, 1, 0)));
                MATH((swiglu_act(2, 3, 2)));
#endif
                mm_commit();
                tile_regs_wait();
#if EX_ACT && !EX_ACTMATH
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                PACK((swiglu_act(0, 1, 0)));
                PACK((swiglu_act(2, 3, 2)));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
                pack_tile<true>(0, cb_h, m * NB + 2 * s);
                pack_tile<true>(2, cb_h, m * NB + 2 * s + 1);
                tile_regs_release();
            }
        };
        auto down = [&](uint32_t m, uint32_t j) {
            drain_packer();
            reconfig_data_format(cb_dn, cb_h);
            pack_reconfig_data_format(cb_part);
            PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
            matmul_block_init<EX_ROWMOP != 0>(cb_h, cb_dn, 0, DN_CT, 1, NB);
            for (uint32_t c = 0; c < DT; c += DN_CT) {
                tile_regs_acquire();
                EX_MM(cb_h, cb_dn, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
                mm_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DN_CT; ++i) {
                    pack_tile<true>(i, cb_part, m * DT + c + i);
                }
                tile_regs_release();
            }
        };
        cbgu.wait_front(GU_TILES);
        cbh.reserve_back(H_MAX);
        for (uint32_t m = 0; m < mt; ++m) {
            gate_up(m);
        }
        cbh.push_back(H_MAX);
        cbgu.pop_front(GU_TILES);
        for (uint32_t j = 0; j < EX_J; ++j) {
            const bool next = j + 1 < EX_J;
            cbdn.wait_front(DN_TILES);
            cbh.wait_front(H_MAX);
            if (next) {
                cbgu.wait_front(GU_TILES);
                cbh.reserve_back(H_MAX);
            }
            for (uint32_t m = 0; m < mt; ++m) {
                if (next) {
                    gate_up(m);
                }
                down(m, j);
            }
            drain_packer();
            if (next) {
                cbh.push_back(H_MAX);
                cbgu.pop_front(GU_TILES);
            }
            cbh.pop_front(H_MAX);
            cbdn.pop_front(DN_TILES);
        }
#else
        for (uint32_t j = 0; j < EX_J; ++j) {
            cbgu.wait_front(GU_TILES);
            cbdn.wait_front(DN_TILES);

            // ---- gate / up + SwiGLU -> hidden (bf16)
            reconfig_data_format(cb_gu, cb_x);
            pack_reconfig_data_format(cb_h);
            PACK((llk_pack_reconfig_l1_acc(0)));
            matmul_block_init<EX_ROWMOP != 0>(cb_x, cb_gu, 0, 4, 1, DT);
            cbh.reserve_back(H_MAX);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t s = 0; s < NB / 2; ++s) {
                    tile_regs_acquire();
                    EX_MM(cb_x, cb_gu, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_W);
#if EX_ACT && EX_ACTMATH
                    MATH((swiglu_act(0, 1, 0)));
                    MATH((swiglu_act(2, 3, 2)));
#endif
                    mm_commit();
                    tile_regs_wait();
#if EX_ACT && !EX_ACTMATH  // EX_NOACT: diagnostic only (no activation: wrong results), the SFPU's share of the time
                    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                    PACK((swiglu_act(0, 1, 0)));
                    PACK((swiglu_act(2, 3, 2)));
                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
                    pack_tile<true>(0, cb_h, m * NB + 2 * s);
                    pack_tile<true>(2, cb_h, m * NB + 2 * s + 1);
                    tile_regs_release();
                }
            }
            cbh.push_back(H_MAX);
            cbh.wait_front(H_MAX);

            // ---- down: partials (fp32) += hidden block @ down block
            drain_packer();  // the hidden packs land before L1 accumulation is turned on
            reconfig_data_format(cb_dn, cb_h);
            pack_reconfig_data_format(cb_part);
            PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
            matmul_block_init<EX_ROWMOP != 0>(cb_h, cb_dn, 0, DN_CT, 1, NB);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t c = 0; c < DT; c += DN_CT) {
                    tile_regs_acquire();
                    EX_MM(cb_h, cb_dn, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
                    mm_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DN_CT; ++i) {
                        pack_tile<true>(i, cb_part, m * DT + c + i);
                    }
                    tile_regs_release();
                }
            }
            drain_packer();  // the next block's accumulating packs must not overtake these
            cbh.pop_front(H_MAX);
            cbgu.pop_front(GU_TILES);
            cbdn.pop_front(DN_TILES);
        }
#endif
        PACK((llk_pack_reconfig_l1_acc(0)));
        cbpart.push_back(P_MAX);
        cbx.pop_front(X_MAX);

        // ---- partials (fp32) -> bf16 rows
        cbpart.wait_front(P_MAX);
        reconfig_data_format_srca(cb_part);
        pack_reconfig_data_format(cb_out);
        copy_init(cb_part);
        pack_untilize_dest_init<DN_CT, DT>(cb_out);
        for (uint32_t m = 0; m < mt; ++m) {
            cbout.reserve_back(DT);
            for (uint32_t c = 0; c < DT; c += DN_CT) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DN_CT; ++i) {
                    copy_tile(cb_part, m * DT + c + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<DN_CT, DT>(cb_out, 1, c / DN_CT);
                tile_regs_release();
            }
            cbout.push_back(DT);
        }
        pack_untilize_uninit(cb_out);
        cbpart.pop_front(P_MAX);
    }
}
