// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, compute. Each core runs its own units (expert, up to unit_tiles row tiles) start to end.
// Per unit:
//   tilize the unit's x tile-rows (bf16) into cb_x;
//   per hidden block j (block_tiles hidden tiles): for each row tile and pair of hidden tiles one matmul over the d
//     tiles into dest [gate h, up h, gate h+1, up h+1] (fp32 dest), the activation on the pack thread in dest, bf16
//     hidden tiles packed out; then the down matmul of the block's hidden tiles into fp32 partials (packer L1
//     accumulation over the blocks);
//   the partials (unpacked straight to dest as fp32) packed untilized to bf16 rows for the writer.
// Precision: x and the hidden activations bf16; gate / up / down accumulate in fp32.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

#if defined(TRISC_PACK) || defined(TRISC_MATH)
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

// out = act(gate, up) in fp32 dest. SWIGLU_OAI: (clamp(up, +-7) + 1) * g * sigmoid(1.702 g), g = clamp(gate, -50, 7);
// otherwise SiLU-GLU: up * gate * sigmoid(gate), the sigmoid's argument clamped to [-50, 80] (below -50 the output is
// ~1e-20 instead of ~0). fp32-accurate (relative error ~3e-7) with few SFPU instructions: the sigmoid's exp as 2^a with
// the scale folded into one multiply (a = g * -1.702 / ln2, or -gate / ln2), a degree-5 polynomial for 2^f on
// f = a - round(a) in [-1/2, 1/2] (relative error 1.7e-7), and the reciprocal of 1 + 2^a (finite and >= 1 after the
// clamps) by two Newton steps with no special cases.
template <int ITERATIONS, bool SWIGLU_OAI>
inline void calculate_routed_expert_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat a;
        if constexpr (SWIGLU_OAI) {
            gate = sfpi::clamp(gate, -50.0f, 7.0f);
            a = gate * sfpi::vConstFloatPrgm1;  // -1.702 / ln2
        } else {
            a = sfpi::clamp(gate, -50.0f, 80.0f) * sfpi::vConstFloatPrgm1;  // -1 / ln2
        }
        // 2^a = 2^j * 2^f, j = round(a)
        sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(a, sfpi::RoundMode::Nearest);
        sfpi::vFloat j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
        sfpi::vFloat f = a - j;
        sfpi::vFloat r = f * 1.326472731307149e-3f + 9.671512991189957e-3f;
        r = r * f + 5.550733581185341e-2f;
        r = r * f + 2.4022242426872253e-1f;
        r = r * f + 6.931470036506653e-1f;
        r = r * f + 1.0f;
        sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
        i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
        sfpi::vFloat den = sfpi::setexp(r, sfpi::exexp(r, sfpi::ExponentMode::Biased) + i) + 1.0f;
        sfpi::vFloat sig = sfpu_reciprocal_iter<2, true>(den);
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];  // loaded late: fewer live registers
        if constexpr (SWIGLU_OAI) {
            up = sfpi::clamp(up, -7.0f, 7.0f) + 1.0f;
        }
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = up * (gate * sig);
        sfpi::dst_reg++;
    }
}

template <bool SWIGLU_OAI>
inline void routed_expert_glu_init() {
    recip_init<false, false>();
    sfpi::vConstFloatPrgm1 = SWIGLU_OAI ? -2.4554669857025146f : -1.4426950216293335f;
}

}  // namespace ckernel::sfpu
#endif

namespace {

constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
constexpr uint32_t cb_gate_up = get_named_compile_time_arg_val("cb_gate_up");
constexpr uint32_t cb_down = get_named_compile_time_arg_val("cb_down");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_hidden = get_named_compile_time_arg_val("cb_hidden");
constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t NB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t MT = get_named_compile_time_arg_val("unit_tiles");
constexpr uint32_t DN_CT = get_named_compile_time_arg_val("down_pack_tiles");  // down output tiles per dest acquire
constexpr bool SWIGLU_OAI = get_named_compile_time_arg_val("swiglu_oai") != 0;

constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");
constexpr uint32_t GU_WIDTH = 2 * NB;
constexpr uint32_t GU_TILES = DT * GU_WIDTH;
constexpr uint32_t DN_TILES = NB * DT;
constexpr uint32_t X_MAX = MT * DT;
constexpr uint32_t H_MAX = MT * NB;
constexpr uint32_t P_MAX = MT * DT;

#if defined(TRISC_PACK) || defined(TRISC_MATH)
FORCE_INLINE void glu(uint32_t gate, uint32_t up, uint32_t out) {
    SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_routed_expert_glu,
        (8, SWIGLU_OAI),
        gate,
        up,
        out,
        ckernel::VectorMode::RC);
}
#endif

FORCE_INLINE void drain_packer() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK)); }

// dest is not cleared between kernels and the matmuls accumulate into it from their first acquire: clear both halves.
FORCE_INLINE void clear_dest() {
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
}

// A value the unpack thread read from L1, given to the math and pack threads.
FORCE_INLINE uint32_t share(uint32_t v) {
    UNPACK(({
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return v;
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_gate_up, cb_hidden);
    clear_dest();
    PACK((llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(ckernel::sfpu::routed_expert_glu_init<SWIGLU_OAI>)));

    CircularBuffer cbxrm(cb_x_rm), cbgu(cb_gate_up), cbdn(cb_down), cbx(cb_x), cbh(cb_hidden), cbpart(cb_partial),
        cbout(cb_out), cbplan(cb_plan);
    cbplan.wait_front(1);
    uint32_t plan_l1 = 0;
    uint32_t units = 0;
    UNPACK(({
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the plan page
        plan_l1 = get_local_cb_interface(cb_plan).fifo_rd_ptr << 4;
        units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1)[0];
    }));
    units = share(units);

    for (uint32_t u = 0; u < units; ++u) {
        uint32_t mt = 0;
        UNPACK(({ mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1)[1 + u * 4 + 2]; }));
        mt = share(mt);

        // x rows (bf16) -> tiles
        reconfig_data_format_srca(cb_x_rm);
        pack_reconfig_data_format(cb_x);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tilize_init(cb_x_rm, DT, cb_x);
        cbx.reserve_back(X_MAX);
        for (uint32_t m = 0; m < mt; ++m) {
            cbxrm.wait_front(DT);
            tilize_block(cb_x_rm, DT, cb_x, 0, m * DT);
            cbxrm.pop_front(DT);
        }
        tilize_uninit(cb_x_rm, cb_x);
        cbx.push_back(X_MAX);
        cbx.wait_front(X_MAX);

        cbpart.reserve_back(P_MAX);
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            cbgu.wait_front(GU_TILES);
            cbdn.wait_front(DN_TILES);

            // gate / up + activation -> hidden (bf16)
            reconfig_data_format(cb_gate_up, cb_x);
            pack_reconfig_data_format(cb_hidden);
            PACK((llk_pack_reconfig_l1_acc(0)));
            matmul_block_init(cb_x, cb_gate_up, 0, 4, 1, DT);
            cbh.reserve_back(H_MAX);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t s = 0; s < NB / 2; ++s) {
                    tile_regs_acquire();
                    matmul_block_k(cb_x, cb_gate_up, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_WIDTH);
                    tile_regs_commit();
                    tile_regs_wait();
                    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                    PACK((glu(0, 1, 0)));
                    PACK((glu(2, 3, 2)));
                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                    pack_tile<true>(0, cb_hidden, m * NB + 2 * s);
                    pack_tile<true>(2, cb_hidden, m * NB + 2 * s + 1);
                    tile_regs_release();
                }
            }
            cbh.push_back(H_MAX);
            cbh.wait_front(H_MAX);

            // partials (fp32) += hidden block @ down block
            drain_packer();  // the hidden packs land before L1 accumulation is turned on
            reconfig_data_format(cb_down, cb_hidden);
            pack_reconfig_data_format(cb_partial);
            PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
            matmul_block_init(cb_hidden, cb_down, 0, DN_CT, 1, NB);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t c = 0; c < DT; c += DN_CT) {
                    tile_regs_acquire();
                    matmul_block_k(cb_hidden, cb_down, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DN_CT; ++i) {
                        pack_tile<true>(i, cb_partial, m * DT + c + i);
                    }
                    tile_regs_release();
                }
            }
            drain_packer();  // the next block's accumulating packs must not overtake these
            cbh.pop_front(H_MAX);
            cbgu.pop_front(GU_TILES);
            cbdn.pop_front(DN_TILES);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cbpart.push_back(P_MAX);
        cbx.pop_front(X_MAX);

        // partials (fp32) -> bf16 rows
        cbpart.wait_front(P_MAX);
        reconfig_data_format_srca(cb_partial);
        pack_reconfig_data_format(cb_out);
        copy_init(cb_partial);
        pack_untilize_dest_init<DN_CT, DT>(cb_out);
        for (uint32_t m = 0; m < mt; ++m) {
            cbout.reserve_back(DT);
            for (uint32_t c = 0; c < DT; c += DN_CT) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DN_CT; ++i) {
                    copy_tile(cb_partial, m * DT + c + i, i);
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
