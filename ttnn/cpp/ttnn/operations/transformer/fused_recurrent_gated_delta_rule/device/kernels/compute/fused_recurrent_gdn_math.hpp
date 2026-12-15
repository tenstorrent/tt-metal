// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The per-token recurrence of the GDN decode op (fused_recurrent_gated_delta_rule), one head, K = Kt*32, V = Vt*32,
// as compute-kernel functions over dataflow buffers the kernel builds once and passes by reference (every buffer is a
// parameter). The caller owns the token loop and the ring of state buffers; decode_token does one token:
//
//   e      = exp(g)                        constants pass: the API's exact exp_tile, faces 0 and 2 of gcol32 -> ecol32
//   c      = q~ . k^                       constants pass: d = k.q on the FPU (Kt products qk16 x qcol32); with Norm,
//                                          the squares of the raw rows on the SFPU give ik = 1/|k| and s_q = scale/|q|.
//                                          c = d ik s_q. e, beta, c, (ik, -, s_q, -) go to ebc16, column 0, bands 0..3
//   r      = [k; q] . S_old                read pass, FPU: qk16 x S tiles -> DEST (row 0 = r_k, row 2 = r_q); then
//                                          r_k * ik and r_q * s_q (band 3): the norm and the scale, never re-packed
//   u      = beta (v - e r_k)              vector pass, SFPU fp32 -> u16 (row 0 = u, rows 1-15 exactly 0)
//   o      = e r_q + c u                   vector pass, SFPU fp32 -> out16 (row 0 = o, rows 1-15 0)
//   S_new  = e S_old + k^T u               update pass: exact seed (UnpackToDestFp32 copy_tile), SFPU decay, FPU rank-1
//
// The read and vector passes are one acquire per V tile (the Kt products land in DEST slot 0 and the vector chain runs
// on them there).
//
// Tile shapes live on the buffers (the factory's tile format): qk16, v16, bcol16, craw16, u16, ebc16, out16 are
// 16x32, kT16 is 32x16, everything else 32x32; all fp32. Buffers read by copy_tile (gcol32, v16, bcol16, S, ecol32,
// ebc16) unpack to DEST so the copies are exact. A utd buffer cannot be a matmul operand (the jit-build gives it the
// Float32 unpack format and the matmul then reads garbage from SrcA; measured on Blackhole), so every
// state buffer is a StateDfbs: two aliased buffers over one allocation, `utd` (unpack to DEST, all the flow control,
// the exact seed copies) and `mm` (a format view for the read-pass matmul in1 that is never pushed or popped). Why the
// view needs no flow control of its own: ../fused_recurrent_gdn_cb.hpp. DEST holds 4 fp32 tiles per acquire
// (half-sync); the same code runs under full sync. The packer is re-initialised (pack_init) whenever the output tile
// shape changes, the unpacker MOPs by copy_init / matmul_init per acquire, and the unpacker's per-source tile geometry
// (which only compute_kernel_hw_startup and reconfig_full_operand program, not matmul_init: #49266) by
// reconfig_full_operand before every FPU op whose operand shapes differ from the previous one. Every pass waits for its
// inputs and never pops them; decode_token pops the buffers internal to the token (ecol32, ebc16, u16) and, with
// pop_inputs, the per-token inputs and S_cur (never ones32).
//
// The SFPU work is fused_recurrent_gdn_sfpu.hpp (namespace gdn_decode_sfpu): compositions of compute-API ops.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "../fused_recurrent_gdn_cb.hpp"
#include "fused_recurrent_gdn_sfpu.hpp"

namespace gdn_decode {

// fp32 DEST tiles per acquire with half-sync.
inline constexpr uint32_t kDstTiles = 4;
// S tiles per acquire in the update pass: all four slots, since e is parked in an SFPU register (load_scalar) and
// needs no resident slot.
inline constexpr uint32_t kUpdateGroup = kDstTiles;
// The update pass's run that is one K row of a state with Vt tile columns.
constexpr uint32_t update_run_row(uint32_t Vt) { return Vt < kUpdateGroup ? Vt : kUpdateGroup; }

// The buffers of one token (see ../fused_recurrent_gdn_cb.hpp), built once by the kernel.
template <typename Dfb>
struct TokenDfbs {
    Dfb& qk16;       // Kt x 16x32: row 0 = k^, row 2 = q~ (reader)
    Dfb& kT16;       // Kt x 32x16: column 0 = k^ (reader)
    Dfb& qcol32;     // Kt x 32x32: column 0 = q~ (reader)
    Dfb& v16;        // Vt x 16x32: row 0 = v (reader, utd)
    Dfb& gcol32;     // 32x32: column 0 = g in all 32 rows (reader, utd)
    Dfb& bcol16;     // 16x32: column 0 = beta in rows 0-15 (reader, utd)
    Dfb& ones32;     // 32x32 of 1.0 (reader, once)
    Dfb& ecol32;     // 32x32: column 0 = e (compute, utd; only column 0 of faces 0 and 2 is ever read)
    Dfb& craw16;     // 16x32: [0,0] = c (compute)
    Dfb& u16;        // Vt x 16x32: row 0 = u, rows 1-15 exactly 0 (compute)
    Dfb& out16;      // Vt x 16x32: row 0 = o, rows 1-15 0 (compute -> writer; fp32, the writer converts to bf16)
    Dfb& state_out;  // Kt*Vt x 32x32 (compute -> writer, when emit_state)
    Dfb& ebc16;      // 16x32: column 0 rows 0-3 = e, 4-7 = beta, 8-11 = c, 12-15 = ik, -, s_q, - (compute, utd)
    Dfb& qk16_utd;   // the utd view of qk16 (same L1, never pushed): the norm's exact copies of the rows
    Dfb& ncol16;     // 16x32: column 0 row 0 = ik, row 2 = s_q (compute, utd)
};

// One state buffer (Kt*Vt x 32x32) as its two aliased buffers, `utd` (unpack to DEST, read by copy_tile for the exact
// seed; owns the flow control) and `mm` (the read-pass matmul's format view, never pushed or popped).
template <typename Dfb>
struct StateDfbs {
    Dfb& utd;
    Dfb& mm;
};

// The invariant the mm view rests on, checked under LLK asserts on the unpack thread before each read pass: the view's
// read pointer equals the utd buffer's (both start at the base, and the buffer holds exactly one state that is produced
// and consumed whole, so they stay equal). A no-op in release builds.
// Points the read pointer of a format view (a second buffer over a buffer's allocation that is never pushed or popped)
// at the buffer's current read position, on the unpack thread, so copy_tile through the view reads the tiles the
// buffer's wait_front made visible. Needed for a buffer that holds more than one set of its data (the double-buffered
// token buffers); the state buffers hold exactly one and need no sync.
template <typename Dfb>
void sync_view(Dfb& view, Dfb& dfb) {
    UNPACK((view.evil_set_read_ptr(dfb.get_read_ptr())));
}

template <typename Dfb>
void check_state_views(StateDfbs<Dfb> s) {
    // A statement, not an expression: with asserts on, LLK_ASSERT expands to a do / while block.
    UNPACK(LLK_ASSERT(
        s.utd.get_read_ptr() == s.mm.get_read_ptr(),
        "state buffer views diverged: the mm view needs a single-buffered buffer produced and consumed whole"));
}

// Constants pass (three acquires). 1: ecol32 <- exp(gcol32) on the column-0 vectors (column 0 of all 32 rows; the
// other columns are never read). 2: d = k.q on the FPU (Kt products qk16 x qcol32, [0,0] of slot 0) and, with Norm,
// the squares of the raw rows on the SFPU (exact copies of the qk16 tiles through their utd view, k in row 0 and q in
// row 2, squared and summed in fp32) from which norm_scalars forms the norm tile N (column 0: row 0 = ik = 1/|k|, row 2
// = s_q = scale/|q|; without Norm, 1 and scale; rows 1 and 3 only meet padding rows); c = d * ik * s_q goes to
// craw16 and N to ncol16. 3: the FPU scalar broadcast of craw16[0,0] onto ones32 (c in every element of slot 0),
// copies of ecol32, bcol16 and ncol16, and build_ebcn16 -> ebc16 (column 0 rows 0-3 = e, 4-7 = beta, 8-11 = c,
// 12-15 = ik, -, s_q, -). The vector pass applies band 3 to the read products (k.S * ik, q.S * s_q) and to u before
// the update (u * ik), and that is the whole of the norm and the scale: no input tile is re-packed. Waits gcol32 (1),
// qk16 (Kt), qcol32 (Kt), ones32 (1), bcol16 (1); pushes ecol32 (1) and ebc16 (1); craw16 and ncol16 are produced,
// consumed and popped here.
template <uint32_t Kt, bool Norm, typename Dfb>
ALWI void constants_pass(
    Dfb& gcol,
    Dfb& qk,
    Dfb& qk_utd,
    Dfb& qcol,
    Dfb& ones,
    Dfb& bcol,
    Dfb& ecol,
    Dfb& craw,
    Dfb& ncol,
    Dfb& ebc,
    uint32_t scale_bits) {
    const uint32_t cb_gcol32 = gcol.get_id(), cb_qk16 = qk.get_id(), cb_qk16_utd = qk_utd.get_id();
    const uint32_t cb_qcol32 = qcol.get_id(), cb_ones32 = ones.get_id(), cb_bcol16 = bcol.get_id();
    const uint32_t cb_ecol32 = ecol.get_id(), cb_craw16 = craw.get_id(), cb_ncol16 = ncol.get_id();
    const uint32_t cb_ebc16 = ebc.get_id();
    gcol.wait_front(1);
    qk.wait_front(Kt);
    qcol.wait_front(Kt);
    ones.wait_front(1);
    bcol.wait_front(1);

    // 1. e = exp(g), exact, on column 0.
    ecol.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_gcol32);
    copy_tile(cb_gcol32, 0, 0);
    ckernel::exp_tile_init<false>();
    ckernel::exp_tile<false>(0, ckernel::VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_init(cb_ecol32);
    pack_tile<true>(0, cb_ecol32, 0);
    tile_regs_release();
    ecol.push_back(1);

    // 2. d (FPU) in slot 0; the squares in slot 2 from exact copies into slot 1 (the copies into DEST after SFPU ops
    //    are ordered behind them by the unpack-to-DEST handshake, as the update pass relies on); N in slot 2; then
    //    c = d * ik * s_q in slot 0 with the scalars parked from N ([0,0] = ik; 1/|q| moved from [2,0] to [0,0] of a
    //    copy in slot 1, scaled there to s_q and copied back to N's row 2).
    craw.reserve_back(1);
    ncol.reserve_back(1);
    tile_regs_acquire();
    reconfig_full_operand<SrcOrder::Reverse>(cb_qk16, cb_qcol32);
    matmul_init(cb_qk16, cb_qcol32, 0);
    for (uint32_t ki = 0; ki < Kt; ki++) {
        matmul_tiles(cb_qk16, cb_qcol32, ki, ki, 0);
    }
    if constexpr (Norm) {
        sync_view(qk_utd, qk);
        copy_init(cb_qk16_utd);  // 16x32 utd
        for (uint32_t ki = 0; ki < Kt; ki++) {
            copy_tile(cb_qk16_utd, ki, 1);
            gdn_decode_sfpu::square_acc_rows4(2, 1, ki == 0);
        }
    }
    gdn_decode_sfpu::norm_scalars<Norm>(2);  // N: column 0 = ik (row 0), 1/|q| (row 2)
    gdn_decode_sfpu::vector_chain_init();
    gdn_decode_sfpu::scale_row2(2, 1, scale_bits);  // N: row 2 = s_q = scale/|q|
    ckernel::copy_dest_row(1, 0, 2, 2);             // slot 1: row 0 = s_q (the scalar load reads [0,0] only)
    ckernel::sfpu_bcast_scalar_init();
    ckernel::sfpu_bcast_scalar_load(2);                            // ik
    ckernel::sfpu_mul_bcast_scalar<2>(0, ckernel::VectorMode::R);  // c <- d * ik (rows 0..3)
    ckernel::sfpu_bcast_scalar_load(1);                            // s_q
    ckernel::sfpu_mul_bcast_scalar<2>(0, ckernel::VectorMode::R);  // c <- d * ik * s_q
    tile_regs_commit();
    tile_regs_wait();
    pack_init(cb_craw16);  // 16x32: craw16 and ncol16 alike
    pack_tile<true>(0, cb_craw16, 0);
    pack_tile<true>(2, cb_ncol16, 0);
    tile_regs_release();
    craw.push_back(1);
    ncol.push_back(1);

    // 3. slot 0 = c everywhere (FPU scalar broadcast of craw16[0,0] onto the ones tile), slot 1 = ecol32, slot 2 =
    //    bcol16, slot 3 = ncol16; ebc16 built in place in slot 1 from column 0 rows 0-3 of each.
    craw.wait_front(1);
    ecol.wait_front(1);
    ncol.wait_front(1);
    ebc.reserve_back(1);
    tile_regs_acquire();
    reconfig_full_operand(cb_ones32, cb_craw16);
    mul_bcast_scalar_init(cb_ones32, cb_craw16);
    mul_tiles_bcast_scalar(cb_ones32, cb_craw16, 0, 0, 0);
    copy_init(cb_ecol32);  // 32x32
    copy_tile(cb_ecol32, 0, 1);
    copy_init(cb_bcol16);  // 16x32
    copy_tile(cb_bcol16, 0, 2);
    copy_init(cb_ncol16);  // 16x32
    copy_tile(cb_ncol16, 0, 3);
    gdn_decode_sfpu::build_ebcn16(1, 2, 0, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_init(cb_ebc16);
    pack_tile<true>(1, cb_ebc16, 0);
    tile_regs_release();
    ebc.push_back(1);
    craw.pop_front(1);
    ncol.pop_front(1);
}

// Read + vector pass: per V tile j one acquire does the Kt products qk16 x S_cur[., j] into slot 0 (r_j) and then the
// vector pass's SFPU chain on it. The live data of the 16x32 tiles is in rows 0 and 2 and rows 4-15 are zero
// paddings, so the SFPU ops run on rows 0..3 only (one 4-row band of faces 0 and 1); the constants come from ebc16's
// column 0 (band 0 = e, 1 = beta, 2 = c, 3 = the norm scalars). Waits on the state's utd buffer and unpacks it through
// its mm view, column by column: (j + 1) * Kt tiles before column j, since the reader pushes the t = 0 state in column
// groups of Kt as the columns land (its tiles sit at slot i*Vt + j throughout; the count is the number of landed
// columns times Kt) and every other producer has pushed the whole state before the pass starts. Waits qk16 (Kt), S_cur
// (as above), v16 (Vt), ebc16 (1); pushes u16 (Vt) and out16 (Vt).
template <uint32_t Kt, uint32_t Vt, typename Dfb>
ALWI void read_vector_pass(Dfb& qk, StateDfbs<Dfb> s_cur, Dfb& v, Dfb& ebc, Dfb& u, Dfb& out) {
    const uint32_t cb_s_cur = s_cur.mm.get_id();
    const uint32_t cb_qk16 = qk.get_id(), cb_v16 = v.get_id(), cb_ebc16 = ebc.get_id();
    const uint32_t cb_u16 = u.get_id(), cb_out16 = out.get_id();
    Dfb& s = s_cur.utd;
    qk.wait_front(Kt);
    check_state_views(s_cur);
    v.wait_front(Vt);
    ebc.wait_front(1);
    u.reserve_back(Vt);
    out.reserve_back(Vt);
    reconfig_full_operand<SrcOrder::Reverse>(cb_qk16, cb_s_cur);
    for (uint32_t j = 0; j < Vt; j++) {
        s.wait_front((j + 1) * Kt);  // column j of the state has landed
        tile_regs_acquire();
        matmul_init(cb_qk16, cb_s_cur, 0);
        for (uint32_t ki = 0; ki < Kt; ki++) {
            matmul_tiles(cb_qk16, cb_s_cur, ki, ki * Vt + j, 0);
        }
        copy_init(cb_v16);  // 16x32 tiles
        copy_tile(cb_v16, j, 1);
        copy_tile(cb_ebc16, 0, 2);
        gdn_decode_sfpu::vector_chain_init();
        gdn_decode_sfpu::mul_band0_by(0, 2, 3);  // k.S * ik, q.S * s_q: the norm and the scale
        gdn_decode_sfpu::mul_band0_by(0, 2, 0);  // e r_k (row 0), e r_q (row 2)
        gdn_decode_sfpu::sub_rows4(1, 0);        // v - e r_k
        gdn_decode_sfpu::mul_band0_by(1, 2, 1);  // u = beta (v - e r_k)
        gdn_decode_sfpu::zero_rows_from_1(1);    // the padding rows of u16 exactly zero
        gdn_decode_sfpu::move_row2_to_row0(0);   // e r_q to the output row
        gdn_decode_sfpu::copy_rows4(3, 1);
        gdn_decode_sfpu::mul_band0_by(1, 2, 3);  // u16 carries u * ik: the update's k^T u is k^T (u / |k|)
        gdn_decode_sfpu::mul_band0_by(3, 2, 2);  // c u
        gdn_decode_sfpu::add_rows4(0, 3);        // o = e r_q + c u
        tile_regs_commit();
        tile_regs_wait();
        pack_init(cb_u16);
        pack_tile<true>(1, cb_u16, j);
        pack_tile<true>(0, cb_out16, j);
        tile_regs_release();
    }
    u.push_back(Vt);
    out.push_back(Vt);
}

// Update pass: S_next[i, j] <- e * S_cur[i, j] + kT16[i] x u16[j]. First, in an acquire of its own, ecol32 is copied
// into slot 0 and its [0, 0] parked in an SFPU register (sfpu_bcast_scalar_load) for the whole pass. Then runs of up
// to `run` S tiles per acquire (at most kUpdateGroup = 4), over the tiles in (i, j) order. A run of 4 crosses K rows
// when Vt < 4, so a V-slice of one or two tile columns still fills DEST; a run of one K row (update_run_row) hands
// the writer each row as soon as it is packed, which is faster for a call's last token. The bits do not depend on the
// run. The exact seeds are copied from the utd S_cur into slots 0..3, each is
// decayed by the parked e (sfpu_mul_bcast_scalar, bit-identical to the column broadcast of a uniform column), then the
// rank-1 products accumulate onto the seeded slots. With emit_state every slot is also packed to state_out. s_cur and
// s_next are state buffers; the pass touches their utd buffers only (the mm views are never pushed or popped). The
// outputs are reserved, packed (indices relative to the reservation; the (i, j) order is sequential) and pushed per
// acquire group, so a writer can stream the state tiles while the pass runs. Waits kT16 (Kt), u16 (Vt), S_cur (Kt*Vt),
// ecol32 (1); pushes S_next (Kt*Vt in total) and, with emit_state, state_out (Kt*Vt in total).
template <uint32_t Kt, uint32_t Vt, typename Dfb>
ALWI void update_pass(
    Dfb& kT,
    Dfb& u,
    StateDfbs<Dfb> s_cur,
    Dfb& ecol,
    StateDfbs<Dfb> s_next,
    Dfb& st,
    bool emit_state,
    uint32_t run = kUpdateGroup) {
    constexpr uint32_t kv = Kt * Vt;
    const uint32_t cb_kT16 = kT.get_id(), cb_u16 = u.get_id(), cb_ecol32 = ecol.get_id();
    const uint32_t cb_s_cur = s_cur.utd.get_id(), cb_s_next = s_next.utd.get_id(), cb_state_out = st.get_id();
    Dfb& s = s_cur.utd;
    Dfb& sn = s_next.utd;
    kT.wait_front(Kt);
    u.wait_front(Vt);
    s.wait_front(kv);
    ecol.wait_front(1);
    // Source geometry for the rank-1 matmul (32x16 x 16x32); the copies in the loop only change formats.
    reconfig_full_operand<SrcOrder::Reverse>(cb_kT16, cb_u16);
    // e is one scalar for the whole token, and the parked value outlives the acquire group it was loaded in, so the
    // copy of ecol32 and the load run once here rather than once per group. The loop keeps it parked: its copy, matmul
    // and pack inits leave LREG14 and the ADDR_MOD_7 that sfpu_bcast_scalar_init programs alone. An init that programs
    // LREG12..14 (exp_tile_init and the like) added to the loop would need the init and the load again after it.
    tile_regs_acquire();
    copy_init(cb_s_cur);  // 32x32 utd tiles: ecol32 and S_cur alike
    copy_tile(cb_ecol32, 0, 0);
    ckernel::sfpu_bcast_scalar_init();
    ckernel::sfpu_bcast_scalar_load(0);
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    for (uint32_t p0 = 0; p0 < kv; p0 += run) {
        const uint32_t nn = (kv - p0 < run) ? (kv - p0) : run;
        sn.reserve_back(nn);
        if (emit_state) {
            st.reserve_back(nn);
        }
        tile_regs_acquire();
        copy_init(cb_s_cur);
        for (uint32_t jj = 0; jj < nn; jj++) {
            copy_tile(cb_s_cur, p0 + jj, jj);
        }
        for (uint32_t jj = 0; jj < nn; jj++) {
            ckernel::sfpu_mul_bcast_scalar(jj);  // the decay, bit-identical to a uniform column broadcast
        }
        matmul_init(cb_kT16, cb_u16, 0);
        for (uint32_t jj = 0; jj < nn; jj++) {
            const uint32_t p = p0 + jj;  // tile (i, j) = (p / Vt, p % Vt)
            matmul_tiles(cb_kT16, cb_u16, p / Vt, p % Vt, jj);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_init(cb_s_next);
        for (uint32_t jj = 0; jj < nn; jj++) {
            pack_tile<true>(jj, cb_s_next, jj);
            if (emit_state) {
                pack_tile<true>(jj, cb_state_out, jj);
            }
        }
        tile_regs_release();
        sn.push_back(nn);
        if (emit_state) {
            st.push_back(nn);
        }
    }
}

struct NoHook {
    ALWI void operator()(uint32_t /*pass_done*/) const {}
};

// One token: constants -> read + vector -> update, then pop the token-internal buffers. s_cur is the state the token
// reads (the reader's S at t = 0, the ring after), s_next the ring buffer it writes (left in its buffers for the next
// token); emit_state also packs S_new to state_out. With pop_inputs (the op) the per-token inputs qk16, kT16, qcol32,
// v16, gcol32, bcol16 and s_cur (its utd buffer) are popped at the end as well; ones32 never is. Norm selects the
// in-kernel L2 norm of q and k (raw rows in; 1/|k| and scale/|q| folded into the passes); without it the rows are taken
// as normalised and only `scale` (its fp32 bits) is folded in. The caller must have run
// compute_kernel_hw_startup once (both source orders give the same bits). `hook(p)` is called after pass p
// (0 constants, 1 read + vector, 3 update). update_run is the update pass's run: kUpdateGroup, or update_run_row(Vt)
// for a call's last token.
template <uint32_t Kt, uint32_t Vt, bool Norm = false, typename Dfb, typename Hook = NoHook>
ALWI void decode_token(
    const TokenDfbs<Dfb>& cb,
    StateDfbs<Dfb> s_cur,
    StateDfbs<Dfb> s_next,
    bool emit_state,
    uint32_t scale_bits,
    bool pop_inputs = true,
    Hook&& hook = Hook{},
    uint32_t update_run = kUpdateGroup) {
    constexpr uint32_t kv = Kt * Vt;
    constants_pass<Kt, Norm>(
        cb.gcol32,
        cb.qk16,
        cb.qk16_utd,
        cb.qcol32,
        cb.ones32,
        cb.bcol16,
        cb.ecol32,
        cb.craw16,
        cb.ncol16,
        cb.ebc16,
        scale_bits);
    hook(0);
    read_vector_pass<Kt, Vt>(cb.qk16, s_cur, cb.v16, cb.ebc16, cb.u16, cb.out16);
    hook(1);
    update_pass<Kt, Vt>(cb.kT16, cb.u16, s_cur, cb.ecol32, s_next, cb.state_out, emit_state, update_run);
    hook(3);
    cb.ecol32.pop_front(1);
    cb.ebc16.pop_front(1);
    cb.u16.pop_front(Vt);
    if (pop_inputs) {
        cb.qk16.pop_front(Kt);
        cb.kT16.pop_front(Kt);
        cb.qcol32.pop_front(Kt);
        cb.v16.pop_front(Vt);
        cb.gcol32.pop_front(1);
        cb.bcol16.pop_front(1);
        s_cur.utd.pop_front(kv);
    }
}

}  // namespace gdn_decode
