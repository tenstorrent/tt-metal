// SPDX-License-Identifier: Apache-2.0
// Post-attention worker weight streamer (NCRISC). Streams this worker's O, gate/up and down slices (tiles in
// consumption order, see post_attn.py) from its DRAM bank into one ring CB, several blocks in flight (trids).
// The three stages form one continuous stream: reads of the next stage's weights run while compute waits for
// the all-reduce / norm exchanges, bounded only by the ring size.
//
// Compile-time args: cb_w, block_tiles, tile_bytes, page_bytes, pages_per_block, num_bufs (reads in flight + 1,
// one NoC transaction id each, <= 15), cb_prof, ring_blocks (ring size in blocks, >= num_bufs: a deeper ring keeps
// DRAM streaming through the stage waits with the same reads in flight), in_tag_block (PRE_IN: the block whose
// start holds the tag), next_ring_blocks (PRE_OUT)
// Runtime args: bank_id, vc, then nseg, then per segment: addr (byte address inside the bank), num_blocks
//
// Ring preload across programs (P4 of layer i -> P1 of layer i + 1, which runs right after it on the same cores):
//   PRE_OUT (P4): once compute has consumed its last weight block, reads the first pre_k blocks of the next P1's
//     weight stream into its own ring's L1 (P1's ring is at the same address: both are their program's first CB)
//     and writes a tag {PRE_MAGIC, pre_tag, pre_k} into the last block of P1's ring. RT after the segments:
//     pre_addr, pre_k, pre_tag.
//   PRE_IN (P1, and P4 after P2): if the tag at block in_tag_block of its ring is {PRE_MAGIC, want, k}, the first
//     k blocks of its stream (possibly across segments) are already in place: it clears the tag, pushes them and
//     streams the rest. Any other tag (P1 of the first layer, a program that did not preload, a different L1
//     placement) reads everything from DRAM. RT after the segments: want (0 = off), want2 (0 = off): a second
//     tag {PRE_MAGIC, want2, k2, start} at block in_tag_block - 1 adds k2 blocks if they continue the first
//     (start == blocks found so far; P1 -> P4 preload k1 at block 0, then P2 -> P4 preload k2 at block k1).
//   PRE_EARLY (with PRE_OUT): the preload reads start as soon as ring blocks 0..pre_k-1 are free (compute has
//     popped the blocks last written there) instead of after compute popped every block; the tag is still
//     written after the whole ring is free (its block may hold a live weight block until then).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PRE_MAGIC = 0x9E3779B9u;

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t pages_per_block = get_compile_time_arg_val(4);
    constexpr uint32_t num_bufs = get_compile_time_arg_val(5);
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    static_assert(page_bytes * pages_per_block == block_bytes, "block must be whole pages");
    static_assert(num_bufs >= 2 && num_bufs <= 15, "trid range");
    constexpr uint32_t ring_blocks = get_compile_time_arg_val(7);
    static_assert(ring_blocks >= num_bufs, "ring holds the reads in flight");

    uint32_t a = 0;
    const uint32_t bank_id = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t nseg = get_arg_val<uint32_t>(a++);

    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    auto& iface = get_local_cb_interface(cb_w);
    const uint32_t cb_base = iface.fifo_limit - iface.fifo_size;
    const uint32_t cb_end = cb_base + ring_blocks * block_bytes;
    uint32_t wr = get_write_ptr(cb_w);

    // Global block counters across segments so trids and the ring stay continuous.
    uint32_t issued = 0, pushed = 0, total = 0;
    uint32_t seg_addr[4], seg_blocks[4];
    for (uint32_t s = 0; s < nseg; ++s) {
        seg_addr[s] = get_arg_val<uint32_t>(a++);
        seg_blocks[s] = get_arg_val<uint32_t>(a++);
        total += seg_blocks[s];
    }
    uint32_t seg = 0, seg_issued = 0, src_off = 0;
#ifdef PRE_IN
    {
        const uint32_t want = get_arg_val<uint32_t>(a++);
        constexpr uint32_t in_tag_block = get_compile_time_arg_val(8);
        static_assert(in_tag_block < ring_blocks, "tag inside the ring");
        const uint32_t want2 = get_arg_val<uint32_t>(a++);
        volatile tt_l1_ptr uint32_t* tag =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base + in_tag_block * block_bytes);
        uint32_t k = 0;
        if (want != 0 && tag[0] == PRE_MAGIC && tag[1] == want) {
            k = tag[2];
            if (!(k > 0 && k <= in_tag_block)) {
                k = 0;
            }
        }
        tag[0] = 0;
        tag[1] = 0;
        if constexpr (in_tag_block > 0) {
            volatile tt_l1_ptr uint32_t* tag2 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_base + (in_tag_block - 1) * block_bytes);
            if (want2 != 0 && tag2[0] == PRE_MAGIC && tag2[1] == want2 && tag2[3] == k && tag2[2] > 0 &&
                k + tag2[2] <= in_tag_block - 1) {
                k += tag2[2];
            }
            if (want2 != 0) {
                tag2[0] = 0;
                tag2[1] = 0;
            }
        }
        if (k > total) {
            k = 0;
        }
        if (k > 0) {
            {
                cb_reserve_back(cb_w, block_tiles * k);
                cb_push_back(cb_w, block_tiles * k);
                issued = pushed = k;
                for (uint32_t rem = k; rem > 0;) {  // advance the stream position over the preloaded blocks
                    const uint32_t room = seg_blocks[seg] - seg_issued;
                    if (rem < room) {
                        seg_issued += rem;
                        rem = 0;
                    } else {
                        rem -= room;
                        seg_issued = seg_blocks[seg];
                        if (rem > 0) {
                            ++seg;
                            seg_issued = 0;
                        }
                    }
                }
                src_off = seg_issued * block_bytes;
                wr = cb_base + k * block_bytes;
            }
        }
    }
#endif
    uint64_t base = get_noc_addr_from_bank_id<true>(bank_id, seg_addr[seg]);
    noc_async_read_one_packet_set_state<true>(base, page_bytes, vc);

#ifdef P4_PROF
    constexpr uint32_t cb_prof = get_compile_time_arg_val(6);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
    prof[32] = get_timestamp_32b();
    uint32_t seg_end_block = seg_blocks[0], pseg = 0;
    uint32_t stall = 0;
#endif
    while (pushed < total) {
        while (issued < total && issued - pushed < num_bufs - 1) {
            if (seg_issued == seg_blocks[seg]) {
                ++seg;
                seg_issued = 0;
                src_off = 0;
                base = get_noc_addr_from_bank_id<true>(bank_id, seg_addr[seg]);
                // all in-flight reads use explicit (base, offset): re-arm the state for the new base
                noc_async_read_one_packet_set_state<true>(base, page_bytes, vc);
            }
#ifdef P4_PROF
            const uint32_t ts = get_timestamp_32b();
            cb_reserve_back(cb_w, block_tiles * (issued - pushed + 1));
            stall += get_timestamp_32b() - ts;
#else
            cb_reserve_back(cb_w, block_tiles * (issued - pushed + 1));
#endif
            const uint32_t trid = (issued % num_bufs) + 1;
            noc_async_read_set_trid(trid);
            for (uint32_t p = 0; p < pages_per_block; ++p) {
#ifndef P4_ABL_NOREAD  // timing ablation only: no DRAM reads, compute on whatever the ring holds
                noc_async_read_one_packet_with_state_with_trid(base, src_off, wr, trid);
#endif
                src_off += page_bytes;
                wr += page_bytes;
            }
            if (wr >= cb_end) {
                wr = cb_base;
            }
            ++issued;
            ++seg_issued;
        }
        const uint32_t trid = (pushed % num_bufs) + 1;
        noc_async_read_barrier_with_trid(trid);
        cb_push_back(cb_w, block_tiles);
        ++pushed;
#ifdef P4_PROF
        if (pushed == seg_end_block) {
            prof[33 + pseg] = get_timestamp_32b();
            prof[40 + pseg] = stall;
            ++pseg;
            if (pseg < nseg) {
                seg_end_block += seg_blocks[pseg];
            }
        }
#endif
    }
#ifdef PRE_OUT
    {
        constexpr uint32_t pre_bufs = get_compile_time_arg_val(9);
        static_assert(pre_bufs <= ring_blocks, "the next ring fits in this one");
        const uint32_t pre_addr = get_arg_val<uint32_t>(a++);
        const uint32_t pre_k = get_arg_val<uint32_t>(a++);
        const uint32_t pre_tag = get_arg_val<uint32_t>(a++);
        if (pre_k > 0 && pre_k < pre_bufs) {
#ifdef PRE_EARLY
            // the ring write position is total % ring_blocks: reserving up to the end of the ring plus pre_k blocks
            // waits exactly for the blocks last written at 0..pre_k-1 (if that fits in one ring; else all of it)
            const uint32_t tm = total % ring_blocks;
            const uint32_t need = tm == 0 ? pre_k : (pre_k <= tm ? ring_blocks - tm + pre_k : ring_blocks);
            cb_reserve_back(cb_w, need * block_tiles);
#else
            cb_reserve_back(cb_w, ring_blocks * block_tiles);  // compute has popped every block: the ring is free
#endif
            const uint32_t pbase = cb_base;
            const uint64_t src = get_noc_addr_from_bank_id<true>(bank_id, pre_addr);
            noc_async_read_set_trid(0);
            for (uint32_t off = 0; off < pre_k * block_bytes; off += page_bytes) {
                noc_async_read(src + off, pbase + off, page_bytes);
            }
            noc_async_read_barrier();
#ifdef PRE_EARLY
            cb_reserve_back(cb_w, ring_blocks * block_tiles);  // the tag's block is free only once all are popped
#endif
            volatile tt_l1_ptr uint32_t* tag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pbase + (pre_bufs - 1) * block_bytes);
            tag[1] = pre_tag;
            tag[2] = pre_k;
            tag[0] = PRE_MAGIC;
        }
    }
#endif
#ifdef P4_PROF
    prof[63] = 0xabcd1234u;
#endif
}
