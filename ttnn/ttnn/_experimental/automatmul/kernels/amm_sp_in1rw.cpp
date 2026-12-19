// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NWT R1 (DESIGN.md §2.43 R1): sparse_matmul's in1 reader-writer, RISCV_0 (BRISC) on NoC0, one per core of the sparse
// program (core (x, g): output columns [x pcn, (x + 1) pcn) of the items of group g). It
//   1. reads the mask rows (or the index row) and builds this group's item list (amm_sparse.h; the core's in0 sender
//      builds the same list from the same bytes), and with zero fill the inactive items of its rank as well;
//   2. tells the compute threads the item count through their BRISC mailboxes (tt-metal's sparse factory's RISCV_0
//      batch-valid pattern: mm2d_compute reads mailbox_read(BriscThreadId));
//   3. per item, reads the item's expert's weight tiles block by block (ibw K rows x pcn columns, tile by tile through
//      the weight's TensorAccessor built for NoC0, one block ahead in NSLOT slots under transaction ids, as the batched
//      mode's AMM_IN1_PIPE), and writes the item's output block once the next item's first weight block is pushed
//      (compute never waits for the writer at an item boundary);
//   4. writes zero tiles to its share of the inactive slots (an expanded output) while it would otherwise wait (a read
//      barrier or the next output subblock), so the fill costs no extra time while there is a wait to hide it in;
//   5. completes its posted DRAM writes with the fence (AMM_OUT_POSTED, amm_ow_fence.h: per bank written, one 64 B
//      read of the last 64 B written there, same door and static VC).
//
// DRAM rules (AGENT_RULES): every DRAM request is bank-id addressed through a TensorAccessor built for this RISC's
// noc_index (NoC0: the bank's NoC0 door, static VCs). Reads: weight tiles (<= 4 KiB, any size on NoC0), the mask / index
// row (amm_sparse.h, one command per page up to AMM_SP_RD_MAX). Writes: output and zero tiles, posted with the fence
// when the output is in DRAM (response-VC lock rule (b)); an L1 output is written acked (no DRAM door).
//
// SPM2: AMM_OUT_DSH (a DRAM-sharded output: the fence's bank per page from the accessor), AMM_OUT_TB (block-float
// tiny output tiles: the 64 B-aligned page size).
// SPM7-T16: AMM_IN1_PS (experts in 32x16 tiles: the in1 CB's page, the tile's DRAM-aligned bytes; each read moves the
// tile, get_tile_size, into its page-sized slot, as tt-metal's in1 reader's in1_aligned_tile_size_bytes).
// Compile-time args: TensorAccessorArgs of the weight, then of the mask / index tensor, then of the output (from 0);
// the rest named. Runtime args: 0 weight address, 1 first weight column (x pcn), 2 output address, 3 first output column
// (x pcn), 4 mask / index address, 5 group g (DOOR5: its rank mask when sp_P > 0).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "amm_sparse.h"
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
    constexpr uint32_t NF = get_named_compile_time_arg_val("NF");  // weight / output columns (tiles)
    constexpr uint32_t Mt = get_named_compile_time_arg_val("Mt");  // output rows of an item (tiles)
    constexpr uint32_t ibw = get_named_compile_time_arg_val("ibw");
    constexpr uint32_t pcn = get_named_compile_time_arg_val("pcn");
    constexpr uint32_t sh = get_named_compile_time_arg_val("sh");
    constexpr uint32_t sw = get_named_compile_time_arg_val("sw");
    constexpr uint32_t NSLOT = get_named_compile_time_arg_val("in1_nslot");
    constexpr uint32_t W_E = get_named_compile_time_arg_val("w_experts");     // the weight's expert count
    constexpr uint32_t ZF = get_named_compile_time_arg_val("sp_zero");        // write zeros to the inactive slots
    constexpr uint32_t CAP = get_named_compile_time_arg_val("sp_cap");        // compact output: nnz slots (0: expanded)
    constexpr uint32_t sp_idx = get_named_compile_time_arg_val("sp_idx");  // indexed (the aux ids are expert ids)
    constexpr uint32_t sp_G = get_named_compile_time_arg_val("sp_G");
    constexpr uint32_t cb_in1 = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_sp = get_named_compile_time_arg_val("cb_sparsity");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t nb = Kt / ibw;
    constexpr uint32_t blk_tiles = ibw * pcn;
    constexpr uint32_t sub_tiles = sh * sw;
    constexpr uint32_t out_slot_tiles = Mt * NF;
    constexpr uint32_t KtNt = Kt * NF;
    static_assert(Kt % ibw == 0 && pcn % sw == 0 && Mt % sh == 0, "amm_sp_in1rw: inconsistent blocking");

    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto sp_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<sp_args.next_compile_time_args_offset()>();
    const uint32_t w_addr = get_arg_val<uint32_t>(0), w_col0 = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2), o_col0 = get_arg_val<uint32_t>(3);
    const uint32_t sp_addr = get_arg_val<uint32_t>(4), g = get_arg_val<uint32_t>(5);
    const auto s1 = TensorAccessor(w_args, w_addr);
    const auto so = TensorAccessor(o_args, o_addr);
#ifdef AMM_OUT_TB
    // SPM2: block-float th-row output tiles move as whole 64 B-aligned pages (the CB slot and the buffer's page stride)
    const uint32_t tb1 = get_tile_size(cb_in1), tbo = AMM_OUT_TB;
#else
    const uint32_t tb1 = get_tile_size(cb_in1), tbo = get_tile_size(cb_out);
#endif
#ifdef AMM_IN1_PS
    // SPM7-T16: the in1 slots step by the CB's aligned page (bf8 / bf4 32x16 tiles: 544 / 288 B in 576 / 320 B pages)
    constexpr uint32_t ps1 = AMM_IN1_PS;
#define AMM_SP_PS1 ps1
#else
#define AMM_SP_PS1 tb1
#endif

    // 1. the item lists (scratch: the rows, then each item's slot and expert, then the inactive slots)
    const uint32_t scratch = get_write_ptr(cb_sp);
    const auto lst = amm_sp::build_list<true, ZF != 0, get_named_compile_time_arg_val("sp_T"),
                                                get_named_compile_time_arg_val("sp_E"),
                                                get_named_compile_time_arg_val("sp_pages"),
                                                get_named_compile_time_arg_val("sp_page_bytes"),
                                                get_named_compile_time_arg_val("sp_stride"), sp_idx,
                                                get_named_compile_time_arg_val("sp_d0one"), sp_G, CAP,
                                                get_named_compile_time_arg_val("sp_P")>(
        TensorAccessor(sp_args, sp_addr), scratch, g);
    const uint32_t n = lst.n, nz = lst.nz;
    volatile tt_l1_ptr uint16_t* items = lst.slot;
    volatile tt_l1_ptr uint16_t* experts = lst.aux;
    volatile tt_l1_ptr uint16_t* zitems = lst.zslot;
    // 2. the count to the compute threads
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, n);

    // the first weight tile of item j's expert (stored by the scan; an indexed id past the weight's experts reads the
    // last expert: a wrong result, never another buffer)
    auto w_base = [&](uint32_t j) -> uint32_t {
        uint32_t e = experts[j];
        if constexpr (sp_idx != 0) {
            if (e >= W_E) {
                e = W_E - 1;
            }
        }
        return e * KtNt + w_col0;
    };
#ifdef AMM_SP_BIAS
    // SPM: the indexed mode's per-group bias: item j's bias row (tile row ids[j] of the [E, 32, N] bias, this core's pcn
    // columns) into cb_bias when the item starts (two rows deep: the compute pops one per phase); NoC0, 2 KiB tiles
    constexpr auto b_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sbias = TensorAccessor(b_args, get_arg_val<uint32_t>(6));
    constexpr uint32_t cb_bias = get_named_compile_time_arg_val("cb_bias");
    const uint32_t tbb = get_tile_size(cb_bias);
    auto read_bias = [&](uint32_t j) {
        cb_reserve_back(cb_bias, pcn);
        uint32_t l1 = get_write_ptr(cb_bias);
        uint32_t e = experts[j];
        if (e >= W_E) {
            e = W_E - 1;
        }
        const uint32_t t0 = e * NF + w_col0;
        for (uint32_t w = 0; w < pcn; ++w) {
            noc_async_read(sbias.get_noc_addr(t0 + w), l1, tbb);
            l1 += tbb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_bias, pcn);
    };
#endif
    // item j's output slot: its item index (expanded output, indexed mode), or its global rank (compact: g + j G; DOOR5
    // row-balanced: the group's j-th rank, amm_sparse.h Own::rank_of)
    auto o_base = [&](uint32_t j) -> uint32_t {
        const uint32_t slot = CAP > 0 ? lst.own.rank_of(j) : uint32_t(items[j]);
        return slot * out_slot_tiles + o_col0;
    };

#ifdef AMM_OUT_POSTED
    AmmOwFence fence;
#ifdef AMM_OUT_DSH
    // SPM2: a DRAM-sharded output: page p's bank from the accessor's page map (the bank id, packed in its coordinate
    // table as the accessor's own get_noc_addr reads it: the same bank-id address, this NoC's door), fenced per bank
    auto owrite = [&](uint32_t src, uint32_t p) {
        const auto pm = so.get_bank_and_offset(p);
        const uint32_t bank = (uint32_t(so.dspec().packed_xy_coords()[pm.bank_id]) >> 8) & 0xFFu;
        fence.write(src, so.get_noc_addr(p), tbo, bank, NOC_UNICAST_WRITE_VC);
    };
#else
    auto owrite = [&](uint32_t src, uint32_t p) {
        fence.write(src, so.get_noc_addr(p), tbo, p % NUM_DRAM_BANKS, AMM_OWVC(p));
    };
#endif
#else
    auto owrite = [&](uint32_t src, uint32_t p) { noc_async_write(src, so.get_noc_addr(p), tbo); };
#endif

    // 4. the zero fill, one tile per call while there is a wait to hide it in
    uint32_t zl1 = 0;
    if constexpr (ZF) {
        zl1 = get_write_ptr(cb_zero);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zl1);
        for (uint32_t i = 0; i < tbo / 4; ++i) {
            z[i] = 0;  // bf16 / fp32 / block-float: all-zero bytes are zeros
        }
    }
    uint32_t zi = 0, zr = 0, zc = 0;
    auto zero_one = [&]() -> bool {
        if constexpr (ZF) {
            if (zi >= nz) {
                return false;
            }
            owrite(zl1, uint32_t(zitems[zi]) * out_slot_tiles + zr * NF + o_col0 + zc);
            if (++zc == pcn) {
                zc = 0;
                if (++zr == Mt) {
                    zr = 0;
                    ++zi;
                }
            }
            return true;
        } else {
            return false;
        }
    };

    // 3. weight blocks one ahead; item j's output after item j + 1's first block
    auto read_blk = [&](uint32_t j, uint32_t kb, uint32_t l1, uint32_t gb) {
        noc_async_read_set_trid((gb % 15) + 1);
        uint32_t tid = w_base(j) + kb * ibw * NF;
#ifdef AMM_SP_FASTRD
        // SPM4: a DRAM-interleaved weight (page t in bank t % 8 at w_addr + (t / 8) x AMM_SP_FASTRD, the aligned page;
        // the same bank-id address and NoC0 door as the accessor's get_noc_addr): the block's tiles grouped by bank.
        // Tile (h, w) sits in bank (tid + h NF + w) % 8, so rows h0, h0 + P, h0 + 2P, ... (P = 8 / gcd(NF % 8, 8))
        // share a bank per column: one stateful set (the bank's coordinates) per (h0, w), then one register-light
        // issue per tile; the transaction id stays set (set_state leaves the packet tag)
        {
            constexpr uint32_t PG = AMM_SP_FASTRD;
            constexpr uint32_t C8 = NF % 8;
            constexpr uint32_t P = C8 == 0 ? 1 : (C8 % 2 ? 8 : (C8 % 4 ? 4 : 2));
            constexpr uint32_t HP = P < ibw ? P : ibw;
            constexpr uint32_t STEP_T = P * NF;  // tiles between rows h and h + P (a multiple of 8)
            for (uint32_t h0 = 0; h0 < HP; ++h0) {
                for (uint32_t w = 0; w < pcn; ++w) {
                    const uint32_t t = tid + h0 * NF + w;
                    const uint64_t a0 = get_noc_addr_from_bank_id<true>(t % NUM_DRAM_BANKS, w_addr + (t / NUM_DRAM_BANKS) * PG);
#ifdef AMM_SP_VCMAP
                    noc_async_read_one_packet_set_state<true>(a0, tb1, (AMM_SP_VCMAP >> (2 * (t % NUM_DRAM_BANKS))) & 3);
#else
                    noc_async_read_one_packet_set_state(a0, tb1);
#endif
                    noc_async_read_set_trid((gb % 15) + 1);
                    uint32_t src = uint32_t(a0);
                    uint32_t dst = l1 + (h0 * pcn + w) * AMM_SP_PS1;
                    for (uint32_t h = h0; h < ibw; h += P) {
                        noc_async_read_one_packet_with_state(src, dst);
                        src += (STEP_T / NUM_DRAM_BANKS) * PG;
                        dst += P * pcn * AMM_SP_PS1;
                    }
                }
            }
            noc_async_read_set_trid(0);
            return;
        }
#endif
        for (uint32_t h = 0; h < ibw; ++h) {
            uint32_t t = tid;
            for (uint32_t w = 0; w < pcn; ++w) {
#ifdef AMM_SP_VCMAP
                // SPM4: page t of the interleaved weight is in bank t % 8: its static request VC from the host's map
                noc_async_read(s1.get_noc_addr(t), l1, tb1, noc_index, (AMM_SP_VCMAP >> (2 * (t % NUM_DRAM_BANKS))) & 3);
#else
                noc_async_read(s1.get_noc_addr(t), l1, tb1);
#endif
                l1 += AMM_SP_PS1;
                ++t;
            }
            tid += NF;
        }
        noc_async_read_set_trid(0);
    };
    auto write_out = [&](uint32_t j) {
        DeviceZoneScopedN("SP_OUT");
        const uint32_t ob = o_base(j);
        for (uint32_t sbh = 0; sbh < Mt / sh; ++sbh) {
            for (uint32_t sbw = 0; sbw < pcn / sw; ++sbw) {
                while (!cb_pages_available_at_front(cb_out, sub_tiles)) {
                    zero_one();
                }
                uint32_t src = get_read_ptr(cb_out);
                for (uint32_t h = 0; h < sh; ++h) {
                    uint32_t p = ob + (sbh * sh + h) * NF + sbw * sw;
                    for (uint32_t w = 0; w < sw; ++w) {
                        owrite(src, p);
                        src += tbo;
                        ++p;
                    }
                }
#ifdef AMM_OUT_POSTED
                fence.flushed();  // the subblock's posted data has left L1
#else
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, sub_tiles);
            }
        }
    };

    const uint32_t base = get_write_ptr(cb_in1);  // fresh program: the write pointer at the CB's base
    const uint32_t blk_bytes = blk_tiles * AMM_SP_PS1;
    const uint32_t ntot = n * nb;
    static_assert(NSLOT <= 15, "amm_sp_in1rw: at most 15 blocks in flight (transaction ids 1 .. 15)");
    // SPM2: blocks are issued ahead of the one being consumed, up to max(1, NSLOT - 1) in flight, whenever their slots
    // are free (NSLOT 3: one block ahead, as before; deeper only when the plan says so). Block g lands in slot g mod NSLOT
    // under transaction id g mod 15 + 1.
    uint32_t gi = 0, ji = 0, ki = 0;  // the next block to issue: its global index, item and K block
    auto issue_ahead = [&](uint32_t gb) {
        constexpr uint32_t AHEAD = NSLOT > 1 ? NSLOT - 1 : 1;  // blocks in flight (3 slots: one ahead, as before)
        while (gi < ntot && gi - gb < AHEAD && cb_pages_reservable_at_back(cb_in1, (gi - gb + 1) * blk_tiles)) {
            read_blk(ji, ki, base + (gi % NSLOT) * blk_bytes, gi);
            ++gi;
            if (++ki == nb) {
                ki = 0;
                ++ji;
            }
        }
    };
    uint32_t j = 0, kb = 0;
    for (uint32_t gb = 0; gb < ntot; ++gb) {
#ifdef AMM_SP_BIAS
        if (kb == 0) {
            read_bias(j);
        }
#endif
        {
            DeviceZoneScopedN("SP_RSV");  // (SPM2 zones: the slot wait, then the issue; profiler builds only)
            cb_reserve_back(cb_in1, blk_tiles);
        }
        {
            DeviceZoneScopedN("SP_ISS");
            issue_ahead(gb);  // (block gb itself first when it is not in flight yet: its slot is free now)
        }
        {
            DeviceZoneScopedN("SP_RD");
            const uint32_t trid = (gb % 15) + 1;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
            while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                zero_one();
            }
            invalidate_l1_cache();
        }
        cb_push_back(cb_in1, blk_tiles);
        if (kb == 0 && j > 0) {
            write_out(j - 1);  // the previous item's output: compute has this item's first block already
        }
        if (++kb == nb) {
            kb = 0;
            ++j;
        }
    }
    if (n > 0) {
        write_out(n - 1);
    }
    while (zero_one()) {
    }
#ifdef AMM_OUT_POSTED
    // 5. every write issued: complete them (64 B of the scratch, aligned; the item lists are no longer read)
    fence.finish((scratch + 63u) & ~63u);
#else
    noc_async_write_barrier();
#endif
}
