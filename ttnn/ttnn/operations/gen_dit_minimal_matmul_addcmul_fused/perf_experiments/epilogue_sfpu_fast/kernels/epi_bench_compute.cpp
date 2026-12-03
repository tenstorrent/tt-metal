// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// epilogue_sfpu_fast bench: the fused addcmul epilogue in isolation, single core, every operand resident in L1.
//
//   out[i, j] = R[i, j] + s * (Z[i, j] (+ bias[j])) * g[j]      Z: fp32 block (cb_partials), out: one tile row per push
//
// METHOD (CT arg 3):
//   0 BASE      the op's chain: CopyTile<Z>->D0 | BinaryFpu<Add, Z, bias row> ; UnaryBcast<Row> g->D1 (or CopyTile of a
//               full gate / materialized fp32 gate row) ; CopyTile R->D2 ; Addcmul<D2, D0, D1, D0>{s} ; PackTile D0.
//   1 LREG      raw loop, same unpack / datacopy work, gate row-constant SFPU: gate in LREGs, one SFPMAD per row
//   2 LREG2     as LREG, gate read from faces 0 / 1 only
//   3 CUST3     raw loop, the library SFPU (addcmul_tile): isolates the loop / init structure from the SFPU change
//   4 NOSFPU    (diagnostic, wrong output) raw loop without the SFPU pass: unpack + datacopy + pack only
//   5 SFPUONLY  (diagnostic, wrong output) acquire + LREG SFPU pass + pack, no unpack / datacopy
//   6 IMM3      raw loop, 3-operand SFPU with immediate addresses (the full-gate path; bit-exact to addcmul_tile)
// Every iteration re-pushes the resident residual (the CB is exactly one block deep, so the pages are the same).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.hpp"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/epilogue_sfpu_fast/kernels/epi_sfpu.hpp"
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t CB_P = 24, CB_BIAS = 2, CB_G = 3, CB_R = 4, CB_GT = 5, CB_OUT = 16;
constexpr uint32_t BM = get_compile_time_arg_val(0);
constexpr uint32_t BN = get_compile_time_arg_val(1);
constexpr uint32_t ITERS = get_compile_time_arg_val(2);
constexpr uint32_t METHOD = get_compile_time_arg_val(3);
constexpr bool has_bias = get_compile_time_arg_val(4) != 0;
constexpr bool gate_full = get_compile_time_arg_val(5) != 0;
constexpr bool gate_row_to_dest = get_compile_time_arg_val(6) != 0;  // fp32 gate row materialized, CopyTile
constexpr uint32_t BT = BM * BN;
constexpr uint32_t FP32_ONE_BITS = 0x3f800000u;
constexpr DataFormat addcmul_df = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
constexpr bool gate_lreg_ok = !gate_full && !gate_row_to_dest;  // the gate is a srcB row broadcast (row-constant)
// 16 lreg2mat: materialized bf16 gate row, one hoisted copy_init; 17: its diagnostic without the SFPU pass;
// 18 macromat / 19 macro: the SFPLOADMACRO pass (result in DR) on the materialized / srcB-broadcast gate.
constexpr bool MAT_GATE = METHOD == 16 || METHOD == 17 || METHOD == 18;
constexpr bool MACRO = METHOD == 18 || METHOD == 19;

// ---------------------------------------------------------------- METHOD 0: the op's chain, verbatim
ALWI void base_chain(
    DataflowBuffer& partials_dfb,
    DataflowBuffer& bias_dfb,
    DataflowBuffer& gate_row_dfb,
    DataflowBuffer& gate_tiles_dfb,
    DataflowBuffer& residual_dfb,
    DataflowBuffer& out_dfb,
    uint32_t scalar_bits) {
    using namespace ckl;
    const auto shape = IterationShape::grid(BM, BN).block_size(4);
    constexpr auto in_partials = input(CB_P, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block);
    constexpr auto in_bias =
        input(CB_BIAS, BroadcastDim::Row, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row);
    constexpr auto in_gate_row = input(CB_G, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row);
    constexpr auto in_gate_tiles = input(CB_GT);
    constexpr auto in_residual = input(CB_R);
    using Pack = PackTile<output(CB_OUT, ReservePolicy::PerOuter, PushPolicy::PerOuter), Dst::D0>;
    using Ternary = Addcmul<addcmul_df, Dst::D2, Dst::D0, Dst::D1, Dst::D0>;
    auto run = [&](auto z_elem) {
        if constexpr (gate_full) {
            eltwise_chain(
                shape,
                z_elem,
                CopyTile<in_gate_tiles, Dst::D1>{gate_tiles_dfb},
                CopyTile<in_residual, Dst::D2>{residual_dfb},
                Ternary{scalar_bits},
                Pack{out_dfb});
        } else if constexpr (gate_row_to_dest) {
            eltwise_chain(
                shape,
                z_elem,
                CopyTile<in_gate_row, Dst::D1>{gate_row_dfb},
                CopyTile<in_residual, Dst::D2>{residual_dfb},
                Ternary{scalar_bits},
                Pack{out_dfb});
        } else {
            eltwise_chain(
                shape,
                z_elem,
                UnaryBcast<BroadcastDim::Row, in_gate_row, Dst::D1>{gate_row_dfb},
                CopyTile<in_residual, Dst::D2>{residual_dfb},
                Ternary{scalar_bits},
                Pack{out_dfb});
        }
    };
    if constexpr (has_bias) {
        run(BinaryFpu<BinaryFpuOp::Add, in_partials, in_bias, Dst::D0>{partials_dfb, bias_dfb});
    } else {
        run(CopyTile<in_partials, Dst::D0>{partials_dfb});
    }
}

// ---------------------------------------------------------------- raw loop (METHODS 1..6)
constexpr uint32_t DZ = 0, DR = 1, DG = 2;

template <bool SCALE>
ALWI void sfpu_pass(uint32_t scalar_bits) {
#ifdef TRISC_MATH
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (METHOD == 1 || METHOD == 5 || (METHOD >= 7 && METHOD <= 10)) {
        epi::addcmul_bcast_lreg<DZ, DR, DG, DZ, SCALE, DST_ACCUM_MODE>(scalar_bits);
    } else if constexpr (METHOD == 2 || METHOD == 15 || METHOD == 16) {
        epi::addcmul_bcast_lreg2<DZ, DR, DG, DZ, SCALE, DST_ACCUM_MODE>(scalar_bits);
    } else if constexpr (METHOD == 6) {
        epi::addcmul_full_imm<DZ, DR, DG, DZ, SCALE, DST_ACCUM_MODE>(scalar_bits);
    } else if constexpr (MACRO && gate_full && !SCALE) {
        epi::addcmul_macro_full<DZ, DR, DG>();
    } else if constexpr (MACRO && gate_full) {  // s != 1 with a full gate: the immediate-address sfpi pass into DR
        epi::addcmul_full_imm<DZ, DR, DG, DR, true, DST_ACCUM_MODE>(scalar_bits);
    } else if constexpr (MACRO) {
        epi::addcmul_macro<DZ, DR, DG, SCALE>(scalar_bits);
    } else if constexpr (METHOD == 11 || METHOD == 12) {
        epi::add_scaled_product<DZ, DR, DZ, SCALE, DST_ACCUM_MODE>(scalar_bits);
    }
    math::clear_dst_reg_addr();
#endif
}

// Diagnostic ablations (wrong output by construction): 4 nosfpu, 5 sfpuonly, 7 nopack, 8 nogate, 9 noZ, 10 noR.
constexpr bool DO_G = METHOD != 5 && METHOD != 8;
constexpr bool DO_Z = METHOD != 5 && METHOD != 9;
constexpr bool DO_R = METHOD != 5 && METHOD != 10;
constexpr bool DO_SFPU = METHOD != 4 && METHOD != 13 && METHOD != 14 && METHOD != 17;
constexpr bool DO_PACK = METHOD != 7;
// 11 fpumul HiFi4, 12 fpumul HiFi2: Z * g on the FPU into DZ, R -> DR, SFPU DZ = DZ (* s) + DR.
// 13 fpuacc HiFi4, 14 fpuacc HiFi2: R -> DZ, then ELWMUL accumulates Z * g onto it (no SFPU; s == 1 only).
constexpr bool FPU_PROD = METHOD >= 11 && METHOD <= 14;
constexpr bool FPU_ACC = METHOD == 13 || METHOD == 14;
constexpr MathFidelity FPU_FID = (METHOD == 12 || METHOD == 14) ? MathFidelity::HiFi2 : MathFidelity::HiFi4;

template <bool SCALE>
ALWI void raw_loop(uint32_t scalar_bits) {
    for (uint32_t i = 0; i < BM; ++i) {
        cb_reserve_back(CB_OUT, BN);
        for (uint32_t j = 0; j < BN; ++j) {
            cb_wait_front(CB_R, 1);
            if constexpr (gate_full) {
                cb_wait_front(CB_GT, 1);
            }
            tile_regs_acquire();
            if constexpr (MAT_GATE) {
                // 16: the gate arrives materialized (row 0 replicated over the tile, the reader's job), so all three
                // operands are plain A2D copies under ONE copy_init (hoisted to boot): only the srcA format switches
                // remain, ordered G, R (16-bit) then Z (fp32) -> 2 reconfigs per tile, 0 MOP re-programs.
                reconfig_data_format_srca(CB_P, CB_G);
                if constexpr (has_bias) {
                    copy_init(CB_G);  // the bias add re-programmed the MOPs
                }
                copy_tile(CB_G, j, DG);
                copy_tile(CB_R, 0, DR);
                reconfig_data_format_srca(CB_G, CB_P);
                if constexpr (has_bias) {  // srcB carries only the bias on this path (set at boot)
                    add_bcast_rows_init(CB_P, CB_BIAS);
                    add_tiles_bcast_rows(CB_P, CB_BIAS, i * BN + j, j, DZ);
                } else {
                    copy_tile(CB_P, i * BN + j, DZ);
                }
            } else if constexpr (FPU_PROD) {
                // FPU product: Z * g by ELWMUL (srcA = Z as tf32, exactly what CopyTile feeds the baseline; srcB = the
                // gate, row-broadcast or full). MEASURED NOT EXACT even at HiFi4 (rel RMS 0.00175 vs 0.00168): a
                // precision trade, kept as a menu option only.
                constexpr uint32_t cb_gate = gate_full ? CB_GT : CB_G;
                constexpr BroadcastType gb = gate_full ? BroadcastType::NONE : BroadcastType::ROW;
                if constexpr (FPU_ACC) {  // R first; the product then accumulates onto it
                    reconfig_data_format_srca(CB_P, CB_R);
                    copy_init(CB_R);
                    copy_tile(CB_R, 0, DZ);
                }
                reconfig_data_format_srca(CB_R, CB_P);
                MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, gb, FPU_FID>(CB_P, cb_gate)));
                UNPACK((llk_unpack_AB_init<gb>(CB_P, cb_gate)));
                MATH((llk_math_eltwise_binary<
                      EltwiseBinaryType::ELWMUL,
                      gb,
                      DST_ACCUM_MODE,
                      FPU_FID,
                      EltwiseBinaryReuseDestType::NONE>(CB_P, cb_gate, DZ, false)));
                UNPACK((llk_unpack_AB<gb>(CB_P, cb_gate, i * BN + j, gate_full ? 0 : j)));
                if constexpr (!FPU_ACC) {
                    reconfig_data_format_srca(CB_P, CB_R);
                    copy_init(CB_R);
                    copy_tile(CB_R, 0, DR);
                }
            } else {
                // gate -> DG first (srcB for the row broadcast; srcA / DEST for the materialized / full gate).
                // Format reconfigs are old -> new (a runtime no-op when the formats match), srcA cycling R -> G/Z -> R.
                constexpr uint32_t prev_a = gate_full ? CB_GT : (gate_row_to_dest ? CB_G : CB_R);
                if constexpr (DO_G) {
                    if constexpr (gate_full) {
                        reconfig_data_format_srca(CB_R, CB_GT);
                        copy_init(CB_GT);
                        copy_tile(CB_GT, 0, DG);
                    } else if constexpr (gate_row_to_dest) {
                        reconfig_data_format_srca(CB_R, CB_G);
                        copy_init(CB_G);
                        copy_tile(CB_G, j, DG);
                    } else {
                        if constexpr (has_bias) {
                            reconfig_data_format_srcb(CB_BIAS, CB_G);
                        }
                        ckernel::unary_bcast_init<BroadcastType::ROW>(CB_G);
                        ckernel::unary_bcast<BroadcastType::ROW>(CB_G, j, DG);
                    }
                }
                // Z (+ bias) -> DZ
                if constexpr (DO_Z) {
                    if constexpr (has_bias) {
                        reconfig_data_format_srca(prev_a, CB_P);
                        if constexpr (gate_lreg_ok) {
                            reconfig_data_format_srcb(CB_G, CB_BIAS);
                        }
                        add_bcast_rows_init(CB_P, CB_BIAS);
                        add_tiles_bcast_rows(CB_P, CB_BIAS, i * BN + j, j, DZ);
                    } else {
                        reconfig_data_format_srca(prev_a, CB_P);
                        copy_init(CB_P);
                        copy_tile(CB_P, i * BN + j, DZ);
                    }
                }
                // R -> DR
                if constexpr (DO_R) {
                    reconfig_data_format_srca(CB_P, CB_R);
                    if constexpr (!((METHOD == 15 || METHOD == 19) && !has_bias)) {  // 15 / 19: R reuses Z's copy MOP
                        copy_init(CB_R);
                    }
                    copy_tile(CB_R, 0, DR);
                }
            }  // !FPU_PROD
            if constexpr (DO_SFPU) {
                if constexpr (METHOD == 3) {
                    addcmul_tile<addcmul_df>(DR, DZ, DG, DZ, scalar_bits);
                } else {
                    sfpu_pass<SCALE>(scalar_bits);
                }
            }
            tile_regs_commit();
            cb_pop_front(CB_R, 1);
            if constexpr (gate_full) {
                cb_pop_front(CB_GT, 1);
            }
            tile_regs_wait();
            if constexpr (DO_PACK) {
                pack_tile(MACRO ? DR : DZ, CB_OUT);
            }
            tile_regs_release();
        }
        cb_push_back(CB_OUT, BN);
    }
}

void kernel_main() {
    const uint32_t scalar_bits = get_arg_val<uint32_t>(0);
    static_assert(
        METHOD == 0 || METHOD == 3 || METHOD == 4 || METHOD == 6 || (METHOD >= 11 && METHOD <= 14) || gate_lreg_ok ||
            (METHOD == 19 && (gate_row_to_dest || gate_full)),
        "LREG needs a row-constant gate");
    static_assert(!MACRO || DST_ACCUM_MODE, "the macro pass stores fp32 (16-bit DEST keeps the sfpi RNE path)");
    static_assert(!FPU_PROD || (!has_bias && !gate_row_to_dest), "FPU product: no bias, 16-bit gate");

    // Resident operands: mark them available once.
    cb_reserve_back(CB_P, BT);
    cb_push_back(CB_P, BT);
    if constexpr (has_bias) {
        cb_reserve_back(CB_BIAS, BN);
        cb_push_back(CB_BIAS, BN);
    }
    if constexpr (!gate_full) {
        cb_reserve_back(CB_G, BN);
        cb_push_back(CB_G, BN);
    }

    constexpr uint32_t srcb0 = (MAT_GATE && has_bias) ? CB_BIAS : (gate_lreg_ok ? CB_G : (has_bias ? CB_BIAS : CB_R));
    compute_kernel_hw_startup(CB_R, srcb0, CB_OUT);
    DataflowBuffer partials_dfb(CB_P), out_dfb(CB_OUT), residual_dfb(CB_R), bias_dfb(has_bias ? CB_BIAS : CB_P),
        gate_row_dfb(gate_full ? CB_P : CB_G), gate_tiles_dfb(gate_full ? CB_GT : CB_P);
    if constexpr (METHOD != 0) {
        pack_reconfig_data_format(CB_OUT);
        pack_init(CB_OUT);
        if constexpr (MAT_GATE) {
            copy_init(CB_R);
        }
        addcmul_tile_init();  // SFPU config (ADDR_MOD_7 etc.), once: the datacopy / bcast inits do not touch it
#ifdef TRISC_MATH
        if constexpr (MACRO) {
            epi::addcmul_macro_init();
        }
#endif
    }

    cb_wait_front(CB_P, BT);
    if constexpr (has_bias) {
        cb_wait_front(CB_BIAS, BN);
    }
    if constexpr (!gate_full) {
        cb_wait_front(CB_G, BN);
    }
    for (uint32_t it = 0; it < ITERS; ++it) {
        cb_reserve_back(CB_R, BT);
        cb_push_back(CB_R, BT);
        if constexpr (gate_full) {
            cb_reserve_back(CB_GT, BT);
            cb_push_back(CB_GT, BT);
        }
        if constexpr (METHOD == 0) {
            base_chain(partials_dfb, bias_dfb, gate_row_dfb, gate_tiles_dfb, residual_dfb, out_dfb, scalar_bits);
        } else if (scalar_bits == FP32_ONE_BITS) {
            raw_loop<false>(scalar_bits);
        } else {
            raw_loop<true>(scalar_bits);
        }
        if (it + 1 < ITERS) {
            cb_wait_front(CB_OUT, BT);
            cb_pop_front(CB_OUT, BT);
        }
    }
    cb_pop_front(CB_P, BT);
    if constexpr (has_bias) {
        cb_pop_front(CB_BIAS, BN);
    }
    if constexpr (!gate_full) {
        cb_pop_front(CB_G, BN);
    }
}
