// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy compute, regime `row_shuffle` (row_shuffle_common.hpp): the 16 x 16 transpose of face rows of a
// unit
//     output chunk j, face q, row k  =  source chunk k, face q, row j
// done by the PACKER: each DEST batch holds source faces at consecutive DEST faces, and the packer's own passes read
// row j of up to 8 consecutive DEST faces with all 4 interfaces (DST_STRIDED_MODE: one PACR = the same row of 4
// consecutive DEST faces = 4 output rows) and write it to row j of the output at an L1 row pitch of one face (or one
// chunk): every source face row lands straight in its output slot.
//   cb_in: pages of 4 faces (whole 32 x 32 tiles), laid [k][q] (the reader's chunk reads) or [q][k] (face-column-major
//   reads, q-split units); each DEST batch waits only for the reader's pushes it needs. Chunk-major batches are
//   de-interleaved into DEST [q][k] by the unpack MOP (one pass per face column).
//   split_push (one unit per core) / q-split: cb_out laid [q][j] (pitch one face), each face column pushed on its own,
//   so the writer stores face column 0 while the packer works on face column 1; with WS = 2 (4-byte dtypes) each face
//   column goes out in 2 row pieces, piece-major ([r][j]: a push advances the CB write pointer, so a pushed piece must
//   be a contiguous prefix), so the writes follow the packer inside a face column too;
//   otherwise [j][q] (pitch one chunk), one push per unit, whole-chunk writes.
// Bit-exact: bfloat16 moves as UInt16 (srcA -> 16-bit DEST), float32 / int32 unpack to DEST in 32 bits
// (fp32_dest_acc_en + UnpackToDestFp32 on cb_in): no float conversion anywhere.
//
// RAW LLK, both dtypes (helper / public API bypassed: copy_tile / copy_block and pack_untilize_dest; no kernel_lib
// helper fits: the untilize helper writes whole-tile-row row-major blocks only, no narrow-row / custom-pitch /
// column-offset form — Perf 1, perf_experiments/compute_shuffle: kernel_lib untilize + tilize 5941 ns vs 4213 on the
// Qwen3 split).
//   pack (capability): pack_untilize_dest addresses DEST in whole tiles and always starts at face 0, so faces 1..3 of a
//   DEST tile are unreachable through it, and it drives one interface (one 16-datum row per PACR). The passes here:
//   pack_untilize_dest_init (public) for the ADDR_MODs / row-pitch replay, then own W / Z strides and MOP. LLK pitfall
//   kept out: the LLK untilize MOP increments W BEFORE each PACR and relies on W_Cr = first - 1 wrapping mod 16; with a
//   1-face W stride that wrap reads the other DEST half (rows came out zero), so this MOP increments AFTER the PACR.
//   unpack / math (capability: one call per batch of faces, not per tile): copy_tile is one unpacker <-> math handshake
//   per call (per 16 x 16 face page / per tile).
//     4-byte (Perf 2, perf_experiments/rs_compute_32bit): with unpack-to-DEST each call is ~69 ns fixed + ~8 ns per
//     face (the math -> unpacker DEST-address mailbox, semaphores, DEST context / Z-stride reprogramming). Here ONE raw
//     unpack-to-DEST call per DEST batch of 8 / 16 faces: 77 -> 17 ns per face face-major, 12 chunk-major.
//     bfloat16 (Perf 3, perf_experiments/rs_bf16_batch): the same srcA -> MOVA2D datapath copy_tile uses, batched:
//     ONE unpack MOP per DEST batch of 8 faces (8 x [UNPACR SrcA + dvalid, SrcB dvalid], chunk-major de-interleaved)
//     and ONE math MOP (8 x [MOVA2D 8 rows x 2, SETRWC CLR_AB]); the two threads pace each other on the srcA bank
//     valid bits in hardware. The de-interleave is the capability gap: copy_tile puts a page's faces into consecutive
//     DEST faces in L1 order, so chunk-major pages ([k][q]) would interleave the face columns in DEST and could not be
//     packed with 4-interface passes. Compute-only (1 core): copy_tile + pack_untilize_dest 39 ns per face
//     (pack-paced) -> 14 chunk-major / 12.3 face-major here (unpack + math alone 4.5 ns per face; public copy_tile per
//     4-face page + these passes 12.7 face-major). End to end (Blackhole, bf16): see changelog Perf 3.
//
// Compile-time args: [cb_in, cb_out, kf (faces per DEST batch), push_pages (the reader's push granularity, faces),
// split_push, order, nq, ws, wide (1: 4-byte dtypes, unpack to the 32-bit DEST; 0: bfloat16 via srcA)]. Common args:
// [geometry] (this core's unit count).

#include <stdint.h>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "row_shuffle_common.hpp"
#include "aten_strided_copy_args.hpp"

#ifdef TRISC_PACK
namespace rs_pack {
// W stride (bytes of DEST) = w_faces faces, Z stride = 1 face
inline void set_strides(const uint32_t ocb, const uint32_t w_faces) {
    const uint32_t id = get_output_id(ocb);
    const uint32_t face = SCALE_DATUM_SIZE(pack_src_format[id], FACE_R_DIM * FACE_C_DIM);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(face);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(face * w_faces);
}
inline void restore_strides(const uint32_t ocb) {
    const uint32_t id = get_output_id(ocb);
    const uint32_t face = SCALE_DATUM_SIZE(pack_src_format[id], FACE_R_DIM * FACE_C_DIM);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(face * (tt::constants::TILE_HW / tt::constants::FACE_HW));
}
// The pass MOP: the LLK's untilize MOP increments W BEFORE each PACR and starts every row at W = W_Cr, so its first
// PACR reads W_Cr + 1 (the LLK sets W_Cr = first - 1 mod 16 and relies on wrapping). With a small W stride that wrap
// lands in the other DEST half (measured: rows of passes starting at face 0 of DEST half 0 came out zero). Here the
// increment follows the PACR: per row (outer, 16 face rows): W = W_Cr; (FP / 4 - 1) x [PACR, W += 1]; PACR Last
// (ADDR_MOD_1: next face row); L1 address += row pitch (the init's replay). One pass = FP DEST faces from W_Cr. Each
// PACR drives all 4 packer interfaces, which in DST_STRIDED_MODE read the same row of 4 consecutive DEST faces
// (interface i at +16 rows = +1 face) and write them contiguously: one PACR = 4 output rows of 16 datums; W stride = 4
// faces.
template <uint32_t FP>
inline void program_pass_mop() {
    static_assert(FP == 4 || FP == 8 || FP == 16);
    const uint32_t pacr = TT_OP_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_STRIDED_MODE,
        ADDR_MOD_0,
        p_pacr::ADDR_CNT_CTXT_0,
        0,
        p_pacr::ALL_INTF_ACTIVE,
        0,
        0,
        p_pacr::NO_CTXT_CTRL,
        0,
        0);
    const uint32_t pacr_last = TT_OP_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_STRIDED_MODE,
        ADDR_MOD_1,
        p_pacr::ADDR_CNT_CTXT_0,
        0,
        p_pacr::ALL_INTF_ACTIVE,
        0,
        0,
        p_pacr::NO_CTXT_CTRL,
        0,
        1);
    if constexpr (FP == 4) {  // one PACR per row: W stays at W_Cr
        ckernel::ckernel_template tmp(FACE_R_DIM, 1, pacr_last);
        tmp.set_end_op(lltt::replay_insn(ckernel::packer::replay_buf_offset, 2));
        tmp.program();
    } else {
        ckernel::ckernel_template tmp(FACE_R_DIM, FP / 4 - 1, pacr, TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0));
        tmp.set_start_op(TT_OP_ADDRCRZW(p_setadc::PAC, 0, 0, 0, 0, 0b0010));  // W = W_Cr
        tmp.set_end_ops(pacr_last, lltt::replay_insn(ckernel::packer::replay_buf_offset, 2));
        tmp.program();
    }
}
// the CB write pointer in the packer's L1 address units (16 B, - 1)
inline uint32_t write_addr(const uint32_t ocb) { return get_local_cb_interface(get_output_id(ocb)).fifo_wr_ptr - 1; }
// one pass: rows j = 0..15 of DEST faces (W) w0 .. (4 faces per W) at Z = z, row j of the pass at L1 address addr + j *
// pitch (16-B units), the pass's faces' rows contiguous.
inline void pack_pass_at(const uint32_t addr, const uint32_t w0, const uint32_t z) {
    program_packer_destination(addr);
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0001);                // ch0 z = 0
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, w0);  // W and W_Cr = first face
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b0011);                // ch0 x, y = 0
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Z, z);   // DEST face offset (Z stride = 1 face)
    ckernel::ckernel_template::run();
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    set_dst_write_addr(0);
}
// the same at the CB write pointer + byte_off
inline void pack_pass(const uint32_t ocb, const uint32_t byte_off, const uint32_t w0, const uint32_t z) {
    pack_pass_at(write_addr(ocb) + (byte_off >> 4), w0, z);
}
}  // namespace rs_pack
#endif

// Unpack side: ONE call per DEST batch (kf faces = kf / 4 cb_in pages, contiguous in L1) instead of one per page. A
// copy of _llk_unpack_A_ (llk_unpack_A.h) with a kf-face MOP: the unpacker's L1 (ch0) Z counter simply keeps stepping
// one face per UNPACR. TO_DEST (4-byte dtypes): the unpack-to-DEST path, the DEST (ch1) Z counter steps one face per
// UNPACR too. Else (bfloat16 as UInt16): the srcA path, one srcA bank (+ dvalid) per face plus the SrcB dvalid the
// math's SETRWC CLR_AB consumes, exactly the LLK datacopy MOP's per-face pair, kf times.
#ifdef TRISC_UNPACK
namespace rs_unpack {
// CM (chunk-major cb_in, L1 faces (k, q) at 2k + q): DE-INTERLEAVE into DEST [q][k] — pass q = 0 reads L1 faces 0, 2,
// .. (ch0 Z += 2) into DEST faces 0 .. NF / 2 - 1, the end op rewinds ch0 Z to 1, pass q = 1 reads L1 faces 1, 3, ..
// into DEST faces NF / 2 .. NF - 1 (TO_DEST: ch1 Z += 1 per face; srcA: the math lays the faces out in arrival order).
// Each face column's faces are then contiguous in DEST, so the chunk-major layout packs with the same 4-interface
// passes as the face-major one.
template <uint32_t NF, bool CM, bool TO_DEST>
inline void program_mop() {
    constexpr uint32_t z_inc = (TO_DEST ? 0b00010000 /*ch1 Z += 1*/ : 0) | (CM ? 0b10 : 0b01) /*ch0 Z += 2 / 1*/;
    constexpr uint32_t dvalid = TO_DEST ? 0 : 1;  // srcA: one bank per face
    constexpr uint32_t op =
        TT_OP_UNPACR(SrcA, z_inc, 0, 0, 0, 1 /*OvrdThreadId*/, dvalid, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    constexpr uint32_t srcb_dvalid = TT_OP_UNPACR_NOP(
        SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
    if constexpr (TO_DEST) {
        ckernel::ckernel_template tmp(CM ? 2 : NF, CM ? NF / 2 : 1, op);
        if constexpr (CM) {
            tmp.set_end_op(TT_OP_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 1, 0b0001));  // ch0 Z = 1
        }
        tmp.program();
    } else {
        ckernel::ckernel_template tmp(CM ? 2 : NF, CM ? NF / 2 : 1, op, srcb_dvalid);
        if constexpr (CM) {
            tmp.set_end_op(TT_OP_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 1, 0b0001));  // ch0 Z = 1
        }
        tmp.program();
    }
}
template <bool TO_DEST>
inline void unpack_faces(const uint32_t icb, const uint32_t page) {
    const uint32_t id = get_operand_id(icb);
    const uint32_t address =
        get_local_cb_interface(id).fifo_rd_ptr - 1 + get_local_cb_interface(id).fifo_page_size * page;
    [[maybe_unused]] const uint32_t dst_format = unpack_dst_format[id];
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    cfg[(unp_cfg_context == 0) ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32] =
        address;
    semaphore_post(semaphore::UNPACK_SYNC);
    if constexpr (TO_DEST) {
        ckernel::unpacker::set_dst_write_addr(unp_cfg_context, dst_format);
        ckernel::unpacker::wait_for_dest_available();
    }
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel::ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    if constexpr (TO_DEST) {
        ckernel::unpacker::unpack_to_dest_tile_done(unp_cfg_context, dst_format);
    }
    switch_config_context(unp_cfg_context);
}
}  // namespace rs_unpack
#endif
// Math side. 4-byte: _llk_math_eltwise_unary_datacopy_'s unpack-to-DEST path for NF faces (one DEST-address handoff to
// the unpacker, wait for its tile-done, then the budabackend#2730 zero-flag clears, one per face). bfloat16: the LLK's
// A2D datacopy MOP (eltwise_unary_configure_mop: per face MOVA2D 8 rows x 2 + SETRWC CLR_AB, DEST + 16 rows per face)
// for NF faces, run once per batch; each MOVA2D waits in hardware for the unpacker's srcA bank.
#ifdef TRISC_MATH
namespace rs_math {
template <uint32_t NF>
inline void math_faces(const uint32_t dst_index) {
    math_unpack_to_dest_math_ready();
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
    ckernel::math::math_unpack_to_dest_tile_ready();
    const uint32_t local_tile = dst_index & 3;  // 32-bit DEST: 4 tiles per bank
#pragma GCC unroll 0
    for (uint32_t i = 0; i < NF; i++) {
        TT_ZEROACC(p_zeroacc::CLR_16, 1 /*32-bit*/, 1 /*clear zero flags*/, ADDR_MOD_3, (local_tile << 2) + i);
    }
}
template <uint32_t NF>
inline void program_srca_mop(const uint32_t icb) {
    eltwise_unary_configure_mop<DataCopyType::A2D, DST_ACCUM_MODE>(
        p_mova2d::MOV_8_ROWS, FACE_R_DIM, NF, unpack_dst_format[get_operand_id(icb)]);
}
inline void srca_faces() {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    ckernel::ckernel_template::run();
    ckernel::math::clear_dst_reg_addr();
}
}  // namespace rs_math
#endif

void kernel_main() {
    namespace ct = aten_strided_copy::shuffle_compute_ct;
    constexpr uint32_t cb_in = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t kf = get_compile_time_arg_val(ct::KF);
    constexpr uint32_t push_pages = get_compile_time_arg_val(ct::PUSH_PAGES);
    constexpr bool split_push = get_compile_time_arg_val(ct::SPLIT_PUSH) != 0;
    constexpr uint32_t ORDER = get_compile_time_arg_val(ct::ORDER);
    constexpr uint32_t NQ = get_compile_time_arg_val(ct::NQ);
    constexpr uint32_t WS = get_compile_time_arg_val(ct::WS);       // output pushes per face column, face pitch only
    constexpr bool wide = get_compile_time_arg_val(ct::WIDE) != 0;  // 4-byte dtypes: unpack to the 32-bit DEST
    constexpr uint32_t nk = row_shuffle::NK;
    constexpr bool face_major = ORDER == 1 || NQ == 1;  // cb_in laid [q][k]
    constexpr bool face_pitch = split_push || NQ == 1;  // cb_out laid [q][j] (one face pitch)
    // L1 row pitch in face rows: [q][j] faces (16), [j][q] chunks (32); WS > 1: piece-major [r][j], 16 / WS rows per
    // face per piece
    constexpr uint32_t full_ct = face_pitch ? tt::constants::FACE_HEIGHT / WS : tt::constants::TILE_HEIGHT;
    // pack_untilize_dest_init's block width: the half-face row count (8), which every full_ct above is a multiple of
    constexpr uint32_t HALF_FACE_ROWS = tt::constants::FACE_HEIGHT / 2;
    static_assert(full_ct % HALF_FACE_ROWS == 0);
    constexpr uint32_t PF = tt::constants::TILE_HW / tt::constants::FACE_HW;  // faces per cb_in page (one tile)
    static_assert(WS == 1 || (face_pitch && (nk / kf) % WS == 0));

    const row_shuffle::Geometry g = row_shuffle::load(reinterpret_cast<const tt_l1_ptr uint32_t*>(
        get_common_arg_addr(aten_strided_copy::shuffle_common::COMPUTE_GEOMETRY)));
    const uint32_t n_units = row_shuffle::core_units(g, row_shuffle::core_index(g));

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    // the ADDR_MODs / row-pitch replay the passes use (narrow rows of one face width)
    pack_untilize_dest_init<HALF_FACE_ROWS, full_ct, true, tt::constants::FACE_WIDTH>(cb_out);
    PACK((rs_pack::set_strides(cb_out, 4)));
    if constexpr (wide) {
        // a DEST batch = kf faces; packer passes of 8 source faces (k)
        constexpr uint32_t row_bytes = tt::constants::FACE_WIDTH * sizeof(uint32_t);  // one face row, 4-byte datums
        static_assert(!wide || kf == 8 || kf == 16);
        static_assert(!wide || face_major || kf == 16, "chunk-major: a batch = 8 chunks (both faces)");
        static_assert(!wide || face_major || !face_pitch, "chunk-major + face pitch: bfloat16 only");
        static_assert(!wide || WS == 1 || WS == 2);
        UNPACK((rs_unpack::program_mop<wide ? kf : 8, !face_major, true>()));
        PACK((rs_pack::program_pass_mop<8>()));
        for (uint32_t u = 0; u < n_units; ++u) {
            MaybeDeviceZoneScope("cp_unit");  // the unit's unpacks + scatter passes (input waits included)
            if constexpr (face_major) {
                for (uint32_t q = 0; q < NQ; ++q) {
                    if constexpr (face_pitch) {
                        cb_reserve_back(cb_out, nk);
                    } else if (q == 0) {
                        cb_reserve_back(cb_out, 2 * nk);
                    }
                    for (uint32_t b = 0; b < nk / kf; ++b) {
                        const uint32_t need = (q * nk + (b + 1) * kf + push_pages - 1) / push_pages * push_pages;
                        cb_wait_front(cb_in, need / PF);
                        tile_regs_acquire();
                        UNPACK((rs_unpack::unpack_faces<true>(cb_in, (q * nk + b * kf) / PF)));
                        MATH((rs_math::math_faces<wide ? kf : 8>(0)));
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t h = 0; h < kf / 8; ++h) {
                            const uint32_t k0 = b * kf + h * 8;  // first source face (output row) of the pass
                            // L1 offset: WS 2 -> piece k0 / 8 is at the (advanced) write pointer; WS 1 face pitch ->
                            // rows k0..; chunk pitch -> face q of the [j][q] slots + rows k0..
                            const uint32_t off =
                                WS == 2 ? 0 : (face_pitch ? k0 : q * tt::constants::FACE_HEIGHT + k0) * row_bytes;
                            PACK((rs_pack::pack_pass(cb_out, off, h * 8 / 4, 0)));
                            if constexpr (WS == 2) {
                                cb_push_back(cb_out, nk / WS);
                            }
                        }
                        tile_regs_release();
                    }
                    if constexpr (face_pitch && WS == 1) {
                        cb_push_back(cb_out, nk);
                    }
                }
                if constexpr (!face_pitch) {
                    cb_push_back(cb_out, 2 * nk);
                }
            } else {
                // chunk-major [k][q]: page t = chunks 2t, 2t + 1; batch b = chunks 8b .. 8b + 7, de-interleaved by the
                // unpack MOP into DEST [q][k]: face column q = DEST faces 8q .. 8q + 7
                cb_reserve_back(cb_out, 2 * nk);
                for (uint32_t b = 0; b < 2; ++b) {
                    const uint32_t need = (2 * 8 * (b + 1) + push_pages - 1) / push_pages * push_pages;
                    cb_wait_front(cb_in, need / PF);
                    tile_regs_acquire();
                    UNPACK((rs_unpack::unpack_faces<true>(cb_in, b * (kf / PF))));
                    MATH((rs_math::math_faces<wide ? kf : 8>(0)));
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t q = 0; q < 2; ++q) {
                        // face q of the [j][q] slots, rows 8b..
                        const uint32_t off = (q * tt::constants::FACE_HEIGHT + b * 8) * row_bytes;
                        PACK((rs_pack::pack_pass(cb_out, off, 2 * q, 0)));
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_out, 2 * nk);
            }
            cb_pop_front(cb_in, NQ * nk / PF);
        }
    } else {
        // bfloat16 (UInt16 through srcA into the 16-bit DEST): a DEST batch = kf faces — chunk-major: kf / 2 chunks,
        // both face columns (de-interleaved into DEST [q][k]: one kf / 2-face pass per face column); face-major /
        // q-split: kf faces of one face column, one pass. ONE unpack MOP + ONE math MOP per batch.
        constexpr bool CM = !face_major;
        constexpr uint32_t kfh = wide ? 8 : kf;      // (kernel_main is not a template: keep the discarded branch valid)
        constexpr uint32_t FP = CM ? kfh / 2 : kfh;  // faces per packer pass
        constexpr uint32_t row_bytes = tt::constants::FACE_WIDTH * sizeof(uint16_t);  // one face row
        constexpr uint32_t face_bytes = tt::constants::FACE_HW * sizeof(uint16_t);
        constexpr uint32_t unit_faces = NQ * nk;
        constexpr uint32_t nb = unit_faces / kfh;  // DEST batches per unit
        static_assert(wide || ((kf == 8 || kf == 16) && WS == 1 && unit_faces % kf == 0));
        UNPACK((rs_unpack::program_mop<kfh, CM, false>()));
        MATH((rs_math::program_srca_mop<kfh>(cb_in)));
        PACK((rs_pack::program_pass_mop<FP>()));
        for (uint32_t u = 0; u < n_units; ++u) {
            MaybeDeviceZoneScope("cp_unit");  // the unit's unpacks + scatter passes (input waits included)
            cb_reserve_back(cb_out, unit_faces);
            uint32_t out = 0;  // the unit's cb_out slots (packer L1 address units); face column 0 may be pushed first
            PACK((out = rs_pack::write_addr(cb_out)));
            for (uint32_t b = 0; b < nb; ++b) {
                cb_wait_front(cb_in, ((b + 1) * kfh + push_pages - 1) / push_pages * push_pages / PF);
                tile_regs_acquire();
                UNPACK((rs_unpack::unpack_faces<false>(cb_in, b * (kfh / PF))));
                MATH((rs_math::srca_faces()));
                tile_regs_commit();
                tile_regs_wait();
                const uint32_t f = b * kfh;  // the batch's first face (cb_in order)
                for (uint32_t h = 0; h < (CM ? 2 : 1); ++h) {
                    // chunk-major: face column h of chunks k0 ..; face-major: column f / nk
                    const uint32_t q = CM ? h : f / nk;
                    const uint32_t k0 = CM ? b * (kfh / 2) : f % nk;
                    const uint32_t off = (face_pitch ? q * nk * face_bytes : q * face_bytes) + k0 * row_bytes;
                    PACK((rs_pack::pack_pass_at(out + (off >> 4), h * FP / 4, 0)));
                    if constexpr (face_pitch) {
                        if (CM ? b + 1 == nb : (f + kfh) % nk == 0) {
                            cb_push_back(cb_out, nk);  // face column q is final
                        }
                    }
                }
                tile_regs_release();
            }
            if constexpr (!face_pitch) {
                cb_push_back(cb_out, unit_faces);
            }
            cb_pop_front(cb_in, unit_faces / PF);
        }
    }
    PACK((rs_pack::restore_strides(cb_out)));
    pack_untilize_uninit(cb_out);
}
