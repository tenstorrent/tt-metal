// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, the plain FPU add of every path that reaches add_compute.cpp's last chain (interleaved stream, in place, the
// tilize / untilize regimes; no broadcast, no number, no vector-unit work: at most a RELU on the sum, which is the
// packer's clamp), without compute_kernel_lib::eltwise_chain.
//
// The DEST sections, the handshakes and the LLK calls are the chain's for this chain, one for one: per group of g
// tiles (g = the handshake quantum, clamped to DEST like the chain's block), acquire, wait a / b, add_tiles per tile,
// pop a / b, commit; wait, reserve out, pack_tile per tile, push out, release. The boot is the chain's boot for it
// (pack reconfig of cb_out, srcA / srcB reconfig of a / b, add_init). Results are bit-equal: the same instructions
// reach the engines, but for the release.
//
// The release (release_keep_dest) is tile_regs_release without its
// ZEROACC. ELWADD writes every DEST row a section packs, so a DEST group needs no clearing before math reuses it, and
// no program reads our DEST after us: every compute kernel's math thread clears all of DEST before its kernel_main
// (chlkc_list.h, run_kernel: ckernel::zeroacc()). The clear stood on the packer's thread after each section, the last
// one on the call's tail. Raw LLK calls instead of tile_regs_release (reg_api.h ->
// _llk_pack_dest_semaphore_section_done_), which has no FPU-path release without the clear: this is the LLK's own
// release on its unpack-to-dest path (llk_pack_dest_section_done), which clears nothing: the semaphore get stalled on
// the packer, then the half-sync flip. Results are bit-equal with tile_regs_release.
//
// What differs: the unpack thread's wait for a / b (wait_queued). DataflowBuffer::wait_front on the unpack thread is
// llk_wait_tiles, which issues the tile-counter wait (TT_WAIT_TILES: it stalls the unpacker's instruction stream until
// the entries are posted) and then spins the RISC on the SYNC busy bit until that wait has resolved
// (ckernel::wait_sync_idle), so that a RISC-side L1 read of the entries is safe after it. This kernel never reads the
// entries from the RISC; the unpacker reads them, behind the Tensix wait. Without the spin the unpack thread queues the
// section's unpacks (address set-up and the MOP) and its pops behind the wait before the data lands, instead of
// building them only after it lands.
//
// Raw LLK calls instead of compute_kernel_lib::eltwise_chain (BinaryFpu + PackTile) and DataflowBuffer::wait_front on
// the unpack thread: the chain cannot express a ring wait that does not block the RISC.

#pragma once

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#if defined(TRISC_UNPACK)
#include "llk_io_unpack.h"
#endif

namespace add_lean {

// The unpack thread's wait for n entries of a ring, the Tensix wait only: llk_wait_tiles without its RISC spin
// (wait_sync_idle). Other threads: nothing, as DataflowBuffer::wait_front.
template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
ALWI void wait_queued([[maybe_unused]] DataflowBuffer<Pap, Cap>& buf, [[maybe_unused]] uint32_t n) {
#if defined(TRISC_UNPACK)
    const uint32_t id = buf.get_id();
    LocalDFBInterface& intf = get_local_dfb_interface(id);
    if ((intf.tensix_trisc_mask & (1u << ckernel::csr_read<ckernel::CSR::TRISC_ID>())) == 0) {
        return;
    }
    if (dfb_op_is_split<Pap, Cap, false>(intf)) {
        const uint32_t per_tc = n / intf.num_tcs_to_rr;
        for (uint8_t i = 0; i < intf.num_tcs_to_rr; i++) {
            TT_WAIT_TILES(
                ckernel::p_stall::STALL_UNPACK, per_tc, dfb::get_counter_id(intf.tc_slots[i].packed_tile_counter));
        }
    } else {
        TT_WAIT_TILES(
            ckernel::p_stall::STALL_UNPACK, n, dfb::get_counter_id(intf.tc_slots[intf.tc_idx].packed_tile_counter));
    }
    LLK_TDMA_GUARD_NOTE_WAIT(id);
#endif
}

// tile_regs_release without its ZEROACC (see above): the semaphore get stalled on the packer, then the half-sync flip of
// the packer's DEST offset. Other threads: nothing, as tile_regs_release.
ALWI void release_keep_dest() {
#if defined(TRISC_PACK)
    _llk_sync_get_<p_stall::PACK0>(semaphore::MATH_PACK);
    if constexpr (DST_SYNC_MODE == DstSync::SyncHalf) {
        _update_dest_register_offset_<DST_ACCUM_MODE>();
        _llk_stall_cfg_on_<p_stall::PACK0>();
        _set_packer_dest_registers_<p_pacr::PACK0, DST_SYNC_MODE>();
    }
#endif
}

// n tiles of a and b (this NEO's slice of each ring) into out, in DEST groups of `group` tiles; relu: the packer's
// clamp on the sum.
template <uint32_t CbA, uint32_t CbB, uint32_t CbOut, uint32_t DestLimit, class BufA, class BufB, class BufOut>
ALWI void add_plain(BufA& a, BufB& b, BufOut& out, uint32_t n, uint32_t group, bool relu) {
    if (n == 0) {
        return;
    }
    // the chain's boot for BinaryFpu<Add, a, b> + PackTile<out> with reconfig enabled (no previous format known)
    pack_reconfig_data_format(CbOut);
    reconfig_data_format(CbA, CbB);
    add_init(CbA, CbB, false);
    if (relu) {
        pack_relu_config(ReluConfig::zero());
    }
    const uint32_t g = group == 0 ? 1u : (group > DestLimit ? DestLimit : group);
    for (uint32_t done = 0; done < n; done += g) {
        const uint32_t k = n - done < g ? n - done : g;
        tile_regs_acquire();
        wait_queued(a, k);
        wait_queued(b, k);
        for (uint32_t j = 0; j < k; ++j) {
            add_tiles(CbA, CbB, j, j, j);
        }
        a.pop_front(k);
        b.pop_front(k);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(k);
        for (uint32_t j = 0; j < k; ++j) {
            pack_tile(j, CbOut);
        }
        out.push_back(k);
        release_keep_dest();
    }
    if (relu) {
        pack_relu_config(ReluConfig::none());
    }
}

#if defined(ADD_VALID_FACES)
// add_plain on the valid faces of every ring entry (in_place_valid_faces() on the host): the call's H <= 16,
// so rows 16-31 of every tile page (faces 2, 3) are padding, and with ADD_FACE_ROWS = r < 16 rows r.. of faces 0, 1
// too. The host gives the three rings the tile ttnn.Tile([r, 32]) (F = ADD_VALID_FACES = 2 faces of r rows;
// DataflowBufferSpec tile_format_metadata) and keeps entry_size at the full page: the engines unpack, add and pack F
// faces of r rows of each 32x32 page; the rest of the result's page is left unwritten (it is padding, not part of the
// result). A DEST group holds 64 / (F * max(r, 8)) times the full tiles (DestLimit).
//
// Raw LLK calls instead of add_tiles, add_init's unpack half and pack_tile. The API
// indexes L1 in units of the ring's tile (F faces of r rows), while a ring entry is the full 2048-byte page, and steps
// one face of r rows between faces, while a page's next face is 16 rows on. llk_unpack_AB_init asserts a full tile
// ("this path indexes L1 in whole tiles") and llk_math_eltwise_binary a dst_index under the full-tile DEST capacity.
// So the unpack and the pack take the API's entry index scaled to the page, the unpack MOP steps 16 / r hardware
// tiles between faces, the packer stores one face a MOP run at an index set for it (ttsim implements no packer L1
// step but one: "UnimplementedFunctionality: tensix_pack_op: dst_inc[0]=2"), and the math takes the ring's own
// TensorShape; the waits, pops, DEST sections and handshakes are add_plain's.
template <uint32_t CbA, uint32_t CbB, uint32_t CbOut, uint32_t DestLimit, class BufA, class BufB, class BufOut>
ALWI void add_faces(BufA& a, BufB& b, BufOut& out, uint32_t n, uint32_t group, bool relu) {
    if (n == 0) {
        return;
    }
    pack_reconfig_data_format(CbOut);
    reconfig_data_format(CbA, CbB);
    // add_init's math half (the math init reads the F-face TensorShape of CbA's ring); its unpack half below
    binary_tiles_init<false, EltwiseBinaryType::ELWADD>(CbA, CbB, false);
#if defined(TRISC_UNPACK)
    const uint32_t ida = get_operand_id(CbA);
    const uint32_t idb = get_operand_id(CbB);
    const ckernel::TensorShape ushape = get_operand_tensor_shape(ida);
    // ring tiles (of the API's unit: F faces of face_r_dim rows) from one entry's start to the next: a full page holds
    // 4 faces of 16 rows
    const uint32_t u_per_entry = ckernel::MAX_NUM_FACES * (16u / ushape.face_r_dim) / ushape.total_num_faces();
    {
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
        llk_unpack_program_bfd<bfd_a>(ida);
        llk_unpack_program_bfd<bfd_b>(idb);
        _llk_unpack_binary_operands_init_(bfd_a, bfd_b, ushape, 1);
#if defined(ADD_FACE_ROWS)
        // faces of face_r_dim < 16 rows (ADD_FACE_ROWS): the stock MOP steps the L1 face by one face of face_r_dim
        // rows; a full page's next face is 16 rows on, 16 / face_r_dim of those hardware tiles
        if (ushape.face_r_dim < 16) {
            const uint32_t dinc = ckernel::tiny_face_stride(ushape);
            const uint32_t sinc = 16u / ushape.face_r_dim;
            ckernel::ckernel_template temp(
                1,
                ushape.total_num_faces() - 1,
                TT_OP_UNPACR0_TILE_INC(dinc, sinc, bfd_a, 0),
                TT_OP_UNPACR1_TILE_INC(dinc, sinc, bfd_b, 0));
            temp.set_end_ops(
                TT_OP_UNPACR0_TILE_INC(dinc, sinc, bfd_a, 1), TT_OP_UNPACR1_TILE_INC(dinc, sinc, bfd_b, 1));
            temp.program_bank0_sw_cntl(ckernel::instrn_buffer);
        }
#endif
    }
#endif
#if defined(TRISC_MATH)
    const ckernel::TensorShape mshape = get_operand_tensor_shape(get_operand_id(CbA));
#endif
#if defined(TRISC_PACK)
    const std::uint8_t oid = static_cast<std::uint8_t>(get_output_id(CbOut));
    const ckernel::TensorShape pshape = get_output_tensor_shape(oid);
    const uint32_t p_per_entry = ckernel::MAX_NUM_FACES * (16u / pshape.face_r_dim) / pshape.total_num_faces();
#if defined(ADD_FACE_ROWS)
    // faces of face_r_dim < 16 rows: the packer stores one face a MOP run, at an index set for it (ttsim implements no
    // packer L1 step other than one face: "UnimplementedFunctionality: tensix_pack_op: dst_inc[0]=2")
    const ckernel::TensorShape pface{pshape.face_r_dim, pshape.face_c_dim, 1, 1};
    const bool p_by_face = pshape.face_r_dim < 16;
    const uint32_t p_face_l1 = 16u / pshape.face_r_dim;  // a full page's face stride, in hardware tiles of this face
    if (p_by_face) {
        _llk_pack_mop_config_(ckernel::trisc::BFD_ID_PACK0, 1, pface);
    }
#endif
#endif
    if (relu) {
        pack_relu_config(ReluConfig::zero());
    }
    const uint32_t g = group == 0 ? 1u : (group > DestLimit ? DestLimit : group);
    for (uint32_t done = 0; done < n; done += g) {
        const uint32_t k = n - done < g ? n - done : g;
        tile_regs_acquire();
        wait_queued(a, k);
        wait_queued(b, k);
        for (uint32_t j = 0; j < k; ++j) {
#if defined(TRISC_UNPACK)
            LLK_TDMA_GUARD_NOTE_TDMA(CbA);
            LLK_TDMA_GUARD_NOTE_TDMA(CbB);
            const LocalDFBInterface& ia = get_local_dfb_interface(ida);
            const LocalDFBInterface& ib = get_local_dfb_interface(idb);
            const uint32_t ea = ia.tc_slots[ia.tc_idx].rd_entry_idx + j * ia.stride_size_tiles;
            const uint32_t eb = ib.tc_slots[ib.tc_idx].rd_entry_idx + j * ib.stride_size_tiles;
            _llk_unpack_binary_operands_(ea * u_per_entry, eb * u_per_entry, ushape);
#endif
#if defined(TRISC_MATH)
            _llk_math_eltwise_binary_<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::NONE>(j, mshape);
#endif
        }
        a.pop_front(k);
        b.pop_front(k);
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(k);
        for (uint32_t j = 0; j < k; ++j) {
#if defined(TRISC_PACK)
            LLK_TDMA_GUARD_NOTE_TDMA(CbOut);
            const uint32_t e = get_output_tile_index<false, false>(oid, 0);
#if defined(ADD_FACE_ROWS)
            if (p_by_face) {
                const uint32_t F = pshape.total_num_faces();
                for (uint32_t f = 0; f < F; ++f) {
                    _llk_pack_(j * F + f, e * p_per_entry * F + f * p_face_l1, pface);
                }
                continue;
            }
#endif
            _llk_pack_(j, e * p_per_entry, pshape);
#endif
        }
        out.push_back(k);
        release_keep_dest();
    }
    if (relu) {
        pack_relu_config(ReluConfig::none());
    }
}
#endif

}  // namespace add_lean
