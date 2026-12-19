// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The Sinkhorn steps of compute_mhc_sinkhorn.cpp (logits_to_m, step), shared with compute_mhc_fincoef.cpp. Included
// inside the including kernel's anonymous namespace after it defines the CB indices CB_IN_MM, CB_IN_CP, CB_K, CB_A_MM,
// CB_A_CP, CB_OUT, STEPS, EPS_BITS, BATCH and the formats F32 / BF16.

constexpr uint32_t D_M = 0, D_S = 1;

// A work unit is half a token-tile (16 token rows; the reader puts them in face 0, the other faces stay
// zero), so the SFPU ops run on face 0 only (VectorMode::None) and twice the cores share the tiles. Rows are
// independent (each row is one n x n matrix; K is block diagonal with zeros between the real columns and the pad).
constexpr VectorMode SK_VM = VectorMode::None;

FORCE_INLINE void div_vm(uint32_t a, uint32_t b, uint32_t o) {
    // div_binary_tile's call with the vector mode as a parameter
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_div,
        (APPROX, ckernel::BinaryOp::DIV, 8, DST_ACCUM_MODE),
        a,
        b,
        o,
        SK_VM)));
}

// one step for the nb units at the CB fronts: unit b in dest 2b (m) / 2b + 1 (sums)
FORCE_INLINE void step(uint32_t nb, uint32_t k_tile, bool last) {
    CircularBuffer cbmm(CB_A_MM), cbcp(CB_A_CP), cbo(CB_OUT);
    cbmm.wait_front(nb);
    cbcp.wait_front(nb);
    tile_regs_acquire();
    matmul_init(CB_A_MM, CB_K);
    for (uint32_t b = 0; b < nb; ++b) {
        matmul_tiles(CB_A_MM, CB_K, b, k_tile, 2 * b + D_S);
    }
    copy_init(CB_A_CP);
    for (uint32_t b = 0; b < nb; ++b) {
        copy_tile(CB_A_CP, b, 2 * b + D_M);
    }
    binop_with_scalar_tile_init();
    for (uint32_t b = 0; b < nb; ++b) {
        add_unary_tile(2 * b + D_S, EPS_BITS, SK_VM);
    }
    div_binary_tile_init();
    for (uint32_t b = 0; b < nb; ++b) {
        div_vm(2 * b + D_M, 2 * b + D_S, 2 * b + D_M);
    }
    if (last) {  // the last step: rounded to bf16 in dest (as ttnn.typecast), packed to the bf16 output
        typecast_tile_init<F32, BF16>();
        for (uint32_t b = 0; b < nb; ++b) {
            typecast_tile<F32, BF16>(2 * b + D_M);
        }
    }
    tile_regs_commit();
    cbmm.pop_front(nb);
    cbcp.pop_front(nb);
    tile_regs_wait();
    if (last) {
        cbo.reserve_back(nb);
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t b = 0; b < nb; ++b) {
            pack_tile(2 * b + D_M, CB_OUT);
        }
        cbo.push_back(nb);
    } else {
        cbmm.reserve_back(nb);
        cbcp.reserve_back(nb);
        pack_reconfig_data_format(CB_A_MM);
        for (uint32_t b = 0; b < nb; ++b) {
            pack_tile(2 * b + D_M, CB_A_MM);
        }
        for (uint32_t b = 0; b < nb; ++b) {
            pack_tile(2 * b + D_M, CB_A_CP);
        }
        cbmm.push_back(nb);
        cbcp.push_back(nb);
    }
    tile_regs_release();
}

// MHCSinkhorn.from_affine's ttnn ops before the steps: m = exp(h - mx), h (CB_IN_CP) and the row maxima
// mx (CB_IN_MM, column 0, broadcast over the columns) unpacked to dest exactly, fp32 SFPU subtract and exp (as
// ttnn.subtract / ttnn.exp on fp32), packed to both A CBs for the first step.
FORCE_INLINE void logits_to_m() {
    CircularBuffer cbmx(CB_IN_MM), cbh(CB_IN_CP), cba(CB_A_MM), cbb(CB_A_CP);
    cbmx.wait_front(1);
    cbh.wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_IN_CP);
    copy_init(CB_IN_CP);
    copy_tile(CB_IN_CP, 0, D_M);
    reconfig_data_format_srca(CB_IN_MM);
    unary_bcast_init<BroadcastType::COL>(CB_IN_MM);
    unary_bcast<BroadcastType::COL>(CB_IN_MM, 0, D_S);
    unary_bcast_uninit<BroadcastType::COL>(CB_IN_MM);
    // back to the matmul operand's format (fp32 -> tf32 source registers): the unpack-to-dest CBs' reconfig set the
    // source format to fp32, which the steps' matmul does not reset
    reconfig_data_format_srca(CB_A_MM);
    sub_binary_tile_init();
    sub_binary_tile(D_M, D_S, D_M, SK_VM);
    exp_tile_init<0u>();
    exp_tile<0u>(D_M, SK_VM);
    tile_regs_commit();
    cbmx.pop_front(1);
    cbh.pop_front(1);
    tile_regs_wait();
    cba.reserve_back(1);
    cbb.reserve_back(1);
    pack_reconfig_data_format(CB_A_MM);
    pack_tile(D_M, CB_A_MM);
    pack_tile(D_M, CB_A_CP);
    cba.push_back(1);
    cbb.push_back(1);
    tile_regs_release();
}

