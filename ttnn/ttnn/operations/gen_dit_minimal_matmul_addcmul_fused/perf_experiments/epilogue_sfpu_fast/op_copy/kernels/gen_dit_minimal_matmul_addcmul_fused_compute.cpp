// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_dit_minimal_matmul_addcmul_fused compute — block operations `matmul_accumulate_block` + `addcmul_epilogue_block`
// (op_design.md, Block Operation Realization #3 / #5).
//
//     out = residual + scalar * (A @ B + bias) * gate
//
// Per block of this core's region (m-block, n-block; n fastest):
//   matmul_accumulate_block: the whole K-walk lands in cb_partials (the whole block fronted there, packer L1
//     accumulation across K-blocks; one-K-block walks accumulate K in DEST and pack once). The raw walk
//     kw::matmul_accumulate_interm wherever it is expressible, else compute_kernel_lib::matmul_block<..., Interm, ...>.
//   addcmul_epilogue_block: ONE eltwise_chain pass over IterationShape::grid(block_m, block_n):
//     Z -> D0      bias: BinaryFpu<Add, partials (Block), bias row (Row broadcast, Row mapping)>; else
//     CopyTile<partials> gate -> D1   broadcast: UnaryBcast<Row> of the gate row (Row mapping); full: CopyTile of the
//     streamed gate tile R -> D2      CopyTile of the streamed residual tile Addcmul<DF, D2, D0, D1, D0>{scalar_bits}:
//     D0 = R + scalar * Z * gate (SFPU, fp32 math) PackTile -> cb_output_tiles, one push per tile row (PerOuter)
//   The evaluation order is the task's: bias first, then gate * scalar, then the residual.
//   cb_partials, cb_bias_row and cb_gate_row are fronted by the caller across the chain ((None, None) lifecycles);
//   cb_residual_tiles / cb_gate_tiles stream one tile per step (the chain's PerTile wait / pop).
//
// RAW-LLK (kept from the seed, measured): kw::matmul_accumulate_interm (gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp)
// replaces compute_kernel_lib::matmul_block<..., LastBlockTarget::Interm, ...> wherever it can be expressed: every
// matmul_block flavour writes the DEST offset (SETC16) before each output tile, ~1 FPU cycle per 16-cycle LoFi tile-K;
// the raw walk advances DEST with an address modifier (seed PERF FOCUS 1 whole op 466.3 -> 441.5 us, bit-identical).
// The helper keeps the cases the raw walk cannot express: a multi-column column walk (sb_h > sb_w > 1, 16-bit DEST
// only) and operand residency (WaitAndRetainOnLastBlock).
//
// Operand residency (R1 / R1a / R1e / R1g one-K-block walks). `weight_resident`: the core's single B block is pushed
// once and reused by every M-block of the walk (in1 WaitAndRetainOnLastBlock), popped here after the last block.
// `act_resident` (the twin): each M-block's A is pushed once and reused by its nb_n N-blocks, popped after the last.
//
// Per-stage device zones (PERMANENT -- free with the profiler off). OCCUPANCY, recorded on all three TRISCs:
//   cmp_matmul    the block's whole K-walk (includes the per-K-block waits on A / B)
//   cmp_epilogue  the fused addcmul pass over the block (includes the waits on the rows / residual stream and the
//                 writer's back-pressure on cb_output_tiles). Ablate (CKL_ELTWISE_CHAIN_SKIP_COMPUTE) before ranking.

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/addcmul.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_sfpu_common.h"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/epilogue_sfpu_fast/op_copy/kernels/epi_sfpu.hpp"
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(1);
constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(2);
constexpr uint32_t cb_partials = get_compile_time_arg_val(3);
constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(4);
constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(5);
constexpr uint32_t sb_h = get_compile_time_arg_val(6);
constexpr uint32_t sb_w = get_compile_time_arg_val(7);
constexpr uint32_t block_k_tiles = get_compile_time_arg_val(8);
constexpr uint32_t num_k_blocks = get_compile_time_arg_val(9);
constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(10);
constexpr uint32_t block_n_tiles = get_compile_time_arg_val(11);
constexpr bool has_bias = get_compile_time_arg_val(12) != 0;
constexpr uint32_t cb_bias_row = get_compile_time_arg_val(13);
constexpr uint32_t block_m_tiles = get_compile_time_arg_val(14);
constexpr uint32_t epilogue_block_tiles = get_compile_time_arg_val(15);  // chain DEST lanes per acquire (upper bound)
constexpr bool weight_resident = get_compile_time_arg_val(16) != 0;      // B fronted once, reused per block
constexpr bool act_resident = get_compile_time_arg_val(17) != 0;         // A fronted once per M-block
constexpr bool gate_full = get_compile_time_arg_val(18) != 0;            // the gate streams with the residual
constexpr uint32_t cb_gate_row = get_compile_time_arg_val(19);
constexpr uint32_t cb_gate_tiles = get_compile_time_arg_val(20);
constexpr uint32_t cb_residual_tiles = get_compile_time_arg_val(21);
static_assert(!(weight_resident || act_resident) || num_k_blocks == 1);
static_assert(!(weight_resident && act_resident));

constexpr uint32_t block_tiles = block_m_tiles * block_n_tiles;
// Refinement 1: a float32 broadcast gate under fp32 DEST arrives materialized (the reader replicated row 0 over each
// tile) in cb_gate_row, tagged UnpackToDestFp32: CopyTile (Row mapping) lands it in DEST at fp32, where UnaryBcast<Row>
// would read it through srcB (tf32). A float32 full gate / residual needs no kernel change: CopyTile of a tagged CB
// unpacks straight to DEST (the host's epilogue_to_dest).
#ifndef GM_GATE_ROW_TO_DEST
#define GM_GATE_ROW_TO_DEST 0
#endif
constexpr bool gate_row_to_dest = GM_GATE_ROW_TO_DEST != 0;
static_assert(!gate_row_to_dest || (!gate_full && DST_ACCUM_MODE));

// Refinement 4 (host EPILOGUE_TWO_SLOT, op_design.md perf lamp "Epilogue DEST lanes"): under fp32 DEST the epilogue
// keeps 2 live slots per lane instead of Addcmul's 3 -- Z -> D0, gate -> D1, D0 *= D1 (MulBinary), D0 *= scalar
// (MulUnary, skipped at runtime for scalar 1.0), R -> D1, D0 += D1 (AddBinary): the same fp32 SFPU math in one more
// pass. The streamed residual (and full gate) take a PerBlockSize lifecycle, so the chain runs 2 lanes per fp32
// half-sync DEST window (4 slots) instead of 1 and pays each element's init / reconfig once per 2 tiles. The host sets
// it only for an even block_n: a 2-tile window then never straddles the residual ring's end (rows x block_n pages).
#ifndef GM_EPI_TWO_SLOT
#define GM_EPI_TWO_SLOT 0
#endif
constexpr bool epi_two_slot = GM_EPI_TWO_SLOT != 0;
static_assert(!epi_two_slot || (DST_ACCUM_MODE && block_n_tiles % 2 == 0));
constexpr uint32_t FP32_ONE_BITS = 0x3f800000u;

// Addcmul's DF selects the DEST rounding of its result (ckernel_sfpu_addcmul.h): the DEST width, not the output dtype.
constexpr DataFormat addcmul_df = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;

// FMA step count per K delivery: the balanced split leaves the last K-block narrower; the reader pushes the nominal
// block_k pages, so the garbage tail must never be summed. The K deliveries follow the reader's schedule (Perf 2 head
// ramp, gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp; the identity without GM_K_RAMP).
using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
static_assert(!gm_ks::ramp || num_k_blocks > 1, "a one-K-block walk keeps its single DEST accumulation");
struct LastKBlockInnerDim {
    ALWI uint32_t operator()(uint32_t block, uint32_t /*block_k*/) const { return KS::kv(block); }
};

// Mixed-width N subblocks (GM_RAGGED_N, kw::NSplit): the raw walk covers a block_n that sb_w does not divide with
// ceil(block_n / sb_w) 1-row subblocks of two widths differing by one.
#ifndef GM_RAGGED_N
#define GM_RAGGED_N 0
#endif
constexpr bool ragged_n = GM_RAGGED_N != 0;
constexpr bool ragged_ok = ragged_n && sb_h == 1 && block_n_tiles <= in1_num_subblocks * sb_w &&
                           block_n_tiles > (in1_num_subblocks - 1) * sb_w;
constexpr bool kwalk_expressible = (sb_w >= sb_h || sb_w == 1) && !act_resident && !weight_resident &&
                                   block_m_tiles == in0_num_subblocks * sb_h &&
                                   (block_n_tiles == in1_num_subblocks * sb_w || ragged_ok);
static_assert(!ragged_n || kwalk_expressible, "GM_RAGGED_N needs the raw walk");
// A compaction (head ramp) needs the raw walk with 1 x sb_w subblocks: matmul_block and the sb_h > 1 unpacker stride
// A rows by block_k.
static_assert(!gm_ks::compact_a || (kwalk_expressible && sb_h == 1), "GM_COMPACT_A needs the raw 1 x sb_w K-walk");

ALWI void run_matmul_helper(
    CircularBuffer& act_buf,
    CircularBuffer& weight_buf,
    CircularBuffer& out_buf,
    CircularBuffer& interm_buf,
    const ckl::MatmulBlockShape& shape) {
    ckl::matmul_block<
        /*transpose=*/false,
        /*packer_l1_acc=*/true,
        ckl::LastBlockTarget::Interm,
        ckl::OutputCBLayout::TileRowMajor,
        ckl::matmul_config::InitMode::Short,
        act_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        weight_resident ? ckl::InputPolicy::WaitAndRetainOnLastBlock : ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::NoPostCompute,
        ckl::NoPreKBlock,
        ckl::NoPostKBlock,
        /*untilize_block_ct_dim=*/0,
        LastKBlockInnerDim>(
        act_buf,
        weight_buf,
        out_buf,
        interm_buf,
        shape,
        ckl::NoPostCompute{},
        ckl::NoPreKBlock{},
        /*in1_per_core_w=*/block_n_tiles,
        /*out_row_width=*/block_n_tiles,
        ckl::NoPostKBlock{},
        LastKBlockInnerDim{});
}

// addcmul_epilogue_block (#5): cb_partials (one fronted block) [+ bias row] + gate + residual -> cb_output_tiles.
ALWI void addcmul_epilogue(
    DataflowBuffer& partials_dfb,
    DataflowBuffer& bias_dfb,
    DataflowBuffer& gate_row_dfb,
    DataflowBuffer& gate_tiles_dfb,
    DataflowBuffer& residual_dfb,
    DataflowBuffer& out_dfb,
    uint32_t scalar_bits) {
    using namespace ckl;
    const auto shape = IterationShape::grid(block_m_tiles, block_n_tiles).block_size(epilogue_block_tiles);
    constexpr auto in_partials = input(cb_partials, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block);
    constexpr auto in_bias =
        input(cb_bias_row, BroadcastDim::Row, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row);
    constexpr auto in_gate_row = input(cb_gate_row, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row);
    constexpr auto in_gate_tiles = input(cb_gate_tiles);    // PerTile wait / pop: one streamed tile per step
    constexpr auto in_residual = input(cb_residual_tiles);  // PerTile wait / pop: one streamed tile per step
    using Pack = PackTile<output(cb_output_tiles, ReservePolicy::PerOuter, PushPolicy::PerOuter), Dst::D0>;
    using Ternary = Addcmul<addcmul_df, Dst::D2, Dst::D0, Dst::D1, Dst::D0>;  // D0 = D2 + scalar * D0 * D1

    // The 2-slot chain's streamed operands: one PerBlockSize window per lane group (chunk-local Block index).
    constexpr auto in_residual_blk =
        input(cb_residual_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    constexpr auto in_gate_tiles_blk =
        input(cb_gate_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    using MulG = MulBinary<Dst::D0, Dst::D1, Dst::D0>;
    using AddR = AddBinary<Dst::D0, Dst::D1, Dst::D0>;
    auto run_two_slot = [&](auto z_elem, auto gate_elem) {
        if (scalar_bits == FP32_ONE_BITS) {
            eltwise_chain(
                shape,
                z_elem,
                gate_elem,
                MulG{},
                CopyTile<in_residual_blk, Dst::D1>{residual_dfb},
                AddR{},
                Pack{out_dfb});
        } else {
            eltwise_chain(
                shape,
                z_elem,
                gate_elem,
                MulG{},
                MulUnary<Dst::D0>{scalar_bits},
                CopyTile<in_residual_blk, Dst::D1>{residual_dfb},
                AddR{},
                Pack{out_dfb});
        }
    };
    auto run = [&](auto z_elem) {
        if constexpr (epi_two_slot) {
            if constexpr (gate_full) {
                run_two_slot(z_elem, CopyTile<in_gate_tiles_blk, Dst::D1>{gate_tiles_dfb});
            } else if constexpr (gate_row_to_dest) {
                run_two_slot(z_elem, CopyTile<in_gate_row, Dst::D1>{gate_row_dfb});
            } else {
                run_two_slot(z_elem, UnaryBcast<BroadcastDim::Row, in_gate_row, Dst::D1>{gate_row_dfb});
            }
        } else if constexpr (gate_full) {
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
                CopyTile<in_gate_row, Dst::D1>{gate_row_dfb},  // the materialized row, Row mapping, fp32 to DEST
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

// ---------------------------------------------------------------------------------------------------------------------
// epilogue_sfpu_fast (GM_EPI_FAST): the fused addcmul epilogue as a raw per-tile loop instead of the eltwise chain.
//
// RAW-LLK (bypasses compute_kernel_lib::eltwise_chain + Addcmul). Measured (single-core bench, 13 x 12 fp32 block):
// the chain spends ~390 cycles per tile, of which only ~95 are the SFPU Addcmul; the rest is the per-tile re-init of
// three heterogeneous elements (CopyTile Z, UnaryBcast gate, CopyTile R: three unpack + math MOP re-programs and the
// srcA fp32 <-> 16-bit format switches), which the chain cannot hoist (heterogeneous math MOPs -> no boot hoist), and
// a 3-operand SFPU pass that reads the row-constant gate from DEST on every row. Here:
//   * GM_EPI_FAST 2 (materialized gate: the reader replicates row 0 over each 16-bit gate tile, GM_GATE_ROW_REPLICATE):
//     G, R, Z are all plain A2D copies under ONE copy_init per block; per tile only 2 srcA format switches remain.
//   * GM_EPI_FAST 1: the srcB row broadcast stays (bcast init per tile), R reuses Z's copy MOP (no 3rd re-program).
//   * SFPU (fp32 DEST): SFPLOADMACRO pass -- gate in LREGs per face (even / odd lane groups), per row one SFPLOAD of Z
//     and one SFPLOADMACRO of R scheduling R = Z * g + R and its store; replay buffer. 2 issued instructions per row
//     (the library pass issues 6). Bit-identical to Addcmul for scalar 1.0 (same fused MAD on the same operands);
//     scalar != 1 is folded into the gate (g' = s * g, one fp32 rounding moved, same precision).
//     16-bit DEST: the sfpi LREG-gate pass with the library's RNE store (macro stores would truncate).
//     Full gate: a 3-instruction macro row (s == 1) / the immediate-address sfpi pass (s != 1, library order).
// The helper library has no element for "operand is row-constant within a face" nor for hoisting heterogeneous
// copy inits across a chain step, so neither is expressible through eltwise_chain.
#ifndef GM_EPI_FAST
#define GM_EPI_FAST 0
#endif
constexpr uint32_t epi_fast = GM_EPI_FAST;
constexpr bool epi_mat = epi_fast == 2;
static_assert(!epi_mat || (!gate_full && !gate_row_to_dest), "the materialized 16-bit gate path");
static_assert(epi_fast == 0 || !epi_two_slot);
constexpr uint32_t EDZ = 0, EDR = 1, EDG = 2;

template <bool SCALE>
ALWI void epi_sfpu_pass(uint32_t scalar_bits) {
#ifdef TRISC_MATH
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (DST_ACCUM_MODE) {
        if constexpr (gate_full) {
            if constexpr (SCALE) {
                epi::addcmul_full_imm<EDZ, EDR, EDG, EDR, true, true>(scalar_bits);
            } else {
                epi::addcmul_macro_full<EDZ, EDR, EDG>();
            }
        } else {
            epi::addcmul_macro<EDZ, EDR, EDG, SCALE>(scalar_bits);
        }
    } else {
        if constexpr (gate_full) {
            epi::addcmul_full_imm<EDZ, EDR, EDG, EDR, SCALE, false>(scalar_bits);
        } else {
            epi::addcmul_bcast_lreg2<EDZ, EDR, EDG, EDR, SCALE, false>(scalar_bits);
        }
    }
    math::clear_dst_reg_addr();
#endif
}

template <bool SCALE>
ALWI void addcmul_epilogue_fast_loop(uint32_t scalar_bits) {
    for (uint32_t i = 0; i < block_m_tiles; ++i) {
        cb_reserve_back(cb_output_tiles, block_n_tiles);
        for (uint32_t j = 0; j < block_n_tiles; ++j) {
            const uint32_t zi = i * block_n_tiles + j;
            cb_wait_front(cb_residual_tiles, 1);
            if constexpr (gate_full) {
                cb_wait_front(cb_gate_tiles, 1);
            }
            tile_regs_acquire();
            if constexpr (epi_mat) {
                reconfig_data_format_srca(cb_partials, cb_gate_row);
                if constexpr (has_bias) {
                    copy_init(cb_gate_row);  // the bias add re-programmed the MOPs
                }
                copy_tile(cb_gate_row, j, EDG);
                copy_tile(cb_residual_tiles, 0, EDR);
                reconfig_data_format_srca(cb_gate_row, cb_partials);
                if constexpr (has_bias) {  // srcB carries only the bias on this path
                    add_bcast_rows_init(cb_partials, cb_bias_row);
                    add_tiles_bcast_rows(cb_partials, cb_bias_row, zi, j, EDZ);
                } else {
                    copy_tile(cb_partials, zi, EDZ);
                }
            } else {
                // gate -> EDG (srcB row broadcast, or a full / materialized fp32 gate through copy)
                constexpr uint32_t prev_a =
                    gate_full ? cb_gate_tiles : (gate_row_to_dest ? cb_gate_row : cb_residual_tiles);
                if constexpr (gate_full) {
                    reconfig_data_format_srca(cb_residual_tiles, cb_gate_tiles);
                    copy_init(cb_gate_tiles);
                    copy_tile(cb_gate_tiles, 0, EDG);
                } else if constexpr (gate_row_to_dest) {
                    reconfig_data_format_srca(cb_residual_tiles, cb_gate_row);
                    copy_init(cb_gate_row);
                    copy_tile(cb_gate_row, j, EDG);
                } else {
                    if constexpr (has_bias) {
                        reconfig_data_format_srcb(cb_bias_row, cb_gate_row);
                    }
                    unary_bcast_init<BroadcastType::ROW>(cb_gate_row);
                    unary_bcast<BroadcastType::ROW>(cb_gate_row, j, EDG);
                }
                // Z (+ bias) -> EDZ
                reconfig_data_format_srca(prev_a, cb_partials);
                if constexpr (has_bias) {
                    if constexpr (!gate_full && !gate_row_to_dest) {
                        reconfig_data_format_srcb(cb_gate_row, cb_bias_row);
                    }
                    add_bcast_rows_init(cb_partials, cb_bias_row);
                    add_tiles_bcast_rows(cb_partials, cb_bias_row, zi, j, EDZ);
                } else {
                    copy_init(cb_partials);
                    copy_tile(cb_partials, zi, EDZ);
                }
                // R -> EDR (reuses Z's copy MOP when Z was a plain copy)
                reconfig_data_format_srca(cb_partials, cb_residual_tiles);
                if constexpr (has_bias) {
                    copy_init(cb_residual_tiles);
                }
                copy_tile(cb_residual_tiles, 0, EDR);
            }
            epi_sfpu_pass<SCALE>(scalar_bits);
            tile_regs_commit();
            cb_pop_front(cb_residual_tiles, 1);
            if constexpr (gate_full) {
                cb_pop_front(cb_gate_tiles, 1);
            }
            tile_regs_wait();
            pack_tile(EDR, cb_output_tiles);
            tile_regs_release();
        }
        cb_push_back(cb_output_tiles, block_n_tiles);
    }
}

ALWI void addcmul_epilogue_fast(uint32_t scalar_bits) {
    // Block entry: the K-walk left its own formats / MOPs / address modifiers; set ours (old -> new pairs in the loop
    // assume srcA last held the residual, srcB the gate (or bias)).
    constexpr uint32_t srca0 =
        epi_mat ? cb_partials : (gate_full ? cb_gate_tiles : (gate_row_to_dest ? cb_gate_row : cb_residual_tiles));
    constexpr uint32_t srcb0 =
        has_bias ? cb_bias_row : (gate_full || gate_row_to_dest ? cb_residual_tiles : cb_gate_row);
    reconfig_data_format_srca(srca0);
    reconfig_data_format_srcb(srcb0);
    pack_reconfig_data_format(cb_output_tiles);
    pack_init(cb_output_tiles);
    if constexpr (epi_mat) {
        copy_init(cb_residual_tiles);
    }
    addcmul_tile_init();
#ifdef TRISC_MATH
    if constexpr (DST_ACCUM_MODE) {
        epi::addcmul_macro_init();
    }
#endif
    if (scalar_bits == FP32_ONE_BITS) {
        addcmul_epilogue_fast_loop<false>(scalar_bits);
    } else {
        addcmul_epilogue_fast_loop<true>(scalar_bits);
    }
}

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    // A residency: blocks per M-block (N-blocks, n fastest); A is popped after each group.
    [[maybe_unused]] const uint32_t nb_n = act_resident ? get_arg_val<uint32_t>(1) : 1;
    const uint32_t scalar_bits = get_arg_val<uint32_t>(2);  // the scalar's fp32 bit pattern (read once)

    // matmul maps in0 -> SrcB, in1 -> SrcA: Reverse is mandatory.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_tiles, cb_weight_tiles, cb_output_tiles);

    CircularBuffer act_buf(cb_act_tiles), weight_buf(cb_weight_tiles), out_buf(cb_output_tiles),
        partials_buf(cb_partials);
    // Absent operands (no bias / the other gate kind) bind a stand-in buffer that no chain element names.
    CircularBuffer bias_buf(has_bias ? cb_bias_row : cb_partials);
    CircularBuffer gate_row_buf(gate_full ? cb_partials : cb_gate_row);
    DataflowBuffer partials_dfb(cb_partials), out_dfb(cb_output_tiles), residual_dfb(cb_residual_tiles),
        bias_dfb(has_bias ? cb_bias_row : cb_partials), gate_row_dfb(gate_full ? cb_partials : cb_gate_row),
        gate_tiles_dfb(gate_full ? cb_gate_tiles : cb_partials);

    const auto shape =
        ckl::MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks, sb_h, sb_w, block_k_tiles, KS::n, 1);
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        {
            MaybeDeviceZoneScope("cmp_matmul");
            if constexpr (!kwalk_expressible) {
                run_matmul_helper(act_buf, weight_buf, out_buf, partials_buf, shape);
            } else {
                kw::matmul_accumulate_interm<
                    sb_h,
                    sb_w,
                    in0_num_subblocks,
                    in1_num_subblocks,
                    block_k_tiles,
                    num_k_blocks,
                    last_block_k_tiles,
                    ragged_n,
                    block_n_tiles>(cb_act_tiles, cb_weight_tiles, cb_partials);
            }
        }
        // The walk leaves packer L1 accumulation on after a multi-K-block walk; the epilogue packs fresh tiles.
        pack_reconfig_l1_acc(0);
        {
            MaybeDeviceZoneScope("cmp_epilogue");
            // Caller-managed (None, None) lifecycles: the accumulated block and the block's rows stay fronted across
            // the chain, popped after it.
            partials_buf.wait_front(block_tiles);
            if constexpr (has_bias) {
                bias_buf.wait_front(block_n_tiles);
            }
            if constexpr (!gate_full) {
                gate_row_buf.wait_front(block_n_tiles);
            }
            if constexpr (epi_fast != 0) {
                addcmul_epilogue_fast(scalar_bits);
            } else {
                addcmul_epilogue(
                    partials_dfb, bias_dfb, gate_row_dfb, gate_tiles_dfb, residual_dfb, out_dfb, scalar_bits);
            }
            partials_buf.pop_front(block_tiles);
            if constexpr (has_bias) {
                bias_buf.pop_front(block_n_tiles);
            }
            if constexpr (!gate_full) {
                gate_row_buf.pop_front(block_n_tiles);
            }
        }
        if constexpr (act_resident) {
            if ((block_idx + 1) % nb_n == 0) {
                act_buf.pop_front(block_m_tiles * block_k_tiles);  // the M-block's A, after its last N-block
            }
        }
    }
    if constexpr (weight_resident) {
        if (num_blocks != 0) {
            weight_buf.pop_front(block_k_tiles * block_n_tiles);  // the retained B block, after its last use
        }
    }
}
