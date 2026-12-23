// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Row-major reshape reader. Coalesced: sticks land in the DFB as read. Non-aligned (NONALIGNED defined): each old
// stick is read into an alignment-matched scratch slot, then repacked into new-stick DFB entries with RISC copies.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/reshape_view/codegen/kernels/riscv_copy.h"
#ifdef NONALIGNED
#include "api/scratchpad.h"
#endif

// push_back does not order RISC stores, so the writer's NOC read could see the page before the repack lands. Re-stores
// the copy's final halfword after a compiler barrier, so it is the last RISC store in program order and the drain reads
// back exactly that address whatever width the copy stored with.
FORCE_INLINE void drain_halfword_stores(uint32_t last_addr, uint16_t value) {
    asm volatile("" ::: "memory");
    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(last_addr) = value;
    codegen_kernels::drain_stores(last_addr);
}

void kernel_main() {
    constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);
    // Above 1, a stick is one of this many equal pieces of an input page, and stick indices count pieces.
    constexpr uint32_t chunks_per_stick = get_arg(args::chunks_per_stick);
    constexpr uint32_t aligned_page_size = get_arg(args::aligned_page_size);
    // Sticks the non-aligned path gathers per NOC barrier.
    constexpr uint32_t NABATCH = get_arg(args::nonaligned_batch);
    // Pitch of the repacked new-stick entries in the output DFB.
    constexpr uint32_t cb_page_bytes = get_arg(args::cb_page_bytes);
    // Slack each scratch slot carries beyond the bytes read: one NOC read-alignment unit, a power of two.
    constexpr uint32_t READ_ALIGNMENT = get_arg(args::read_alignment);

    const uint32_t num_reads = get_arg(args::num_reads);
    const uint32_t sticks_per_read = get_arg(args::sticks_per_read);
    const uint32_t start_stick = get_arg(args::start_stick);

    // Reads num_reads work units of sticks_per_read sticks each; the DFB push count can differ from the read count.
#ifndef NONALIGNED
    {
        const uint32_t sticks_per_cb_push = get_arg(args::sticks_per_cb_push);
        const auto s = TensorAccessor(tensor::src);
        Noc noc;
        DataflowBuffer cb(dfb::out);
        uint32_t i_stick = start_stick;
        for (uint32_t iter = 0; iter < num_reads; ++iter) {
            cb.reserve_back(sticks_per_cb_push);
            uint32_t l1_offset = 0;
            for (uint32_t i = 0; i < sticks_per_read; ++i) {
                noc.async_read(
                    s,
                    cb,
                    stick_bytes,
                    {.page_id = i_stick / chunks_per_stick, .offset_bytes = (i_stick % chunks_per_stick) * stick_bytes},
                    {.offset_bytes = l1_offset});
                l1_offset += stick_bytes;
                i_stick++;
            }
            noc.async_read_barrier();
            cb.push_back(sticks_per_cb_push);
        }
    }
#else
    {
        const uint32_t old_stick_size = get_arg(args::old_stick_size);
        const uint32_t new_stick_size = get_arg(args::new_stick_size);
        const uint32_t ratio = get_arg(args::ratio);
        const uint32_t split = get_arg(args::split);
        const auto s = TensorAccessor(tensor::src);

        Noc noc;
        DataflowBuffer cb(dfb::out);
        Scratchpad<uint8_t> cb_scratch(scratch::scratch);

        const uint32_t scratch_addr =
            static_cast<uint32_t>(local_mem::detail::AddressAccess::address(cb_scratch.local_mem()));
#if defined(ARCH_QUASAR)
        // A NoC write does not invalidate the RISC cache, so the repack reads the scratch through the uncached alias.
        const uint32_t scratch_cpu = scratch_addr + MEM_L1_UNCACHED_BASE;
#else
        const uint32_t scratch_cpu = scratch_addr;
#endif
        uint32_t i_stick = start_stick;
        // A NOC read requires source and local-L1 destination addresses to have
        // equal residues modulo the architecture's read alignment (64B on BH,
        // 32B on WH). Keep one alignment margin per slot and shift only the
        // L1 destination, so the source transaction stays within one physical
        // page and never crosses a page or allocation boundary.
        static_assert((READ_ALIGNMENT & (READ_ALIGNMENT - 1)) == 0);
        constexpr uint32_t READ_ALIGNMENT_MASK = READ_ALIGNMENT - 1;
        constexpr uintptr_t WORD_MASK = sizeof(uint64_t) - 1;
        const uint32_t read_size = chunks_per_stick == 1 ? aligned_page_size : stick_bytes;
        const uint32_t scratch_slot_size = read_size + READ_ALIGNMENT;

        if (split) {
            // old > new: each old stick produces ratio new sticks.
            uint32_t remaining = num_reads;
            const uint32_t new_half = new_stick_size / 2;
            while (remaining > 0) {
                uint32_t batch = (remaining < NABATCH) ? remaining : NABATCH;
                uint32_t byte_offsets[NABATCH];
                for (uint32_t b = 0; b < batch; ++b) {
                    const uint32_t page_id = (i_stick + b) / chunks_per_stick;
                    const uint32_t page_offset = ((i_stick + b) % chunks_per_stick) * stick_bytes;
                    uint64_t noc_addr = s.get_noc_addr(page_id, page_offset, noc.get_noc_id());
                    uint32_t scratch_slot = scratch_addr + b * scratch_slot_size;
                    byte_offsets[b] = (noc_addr - scratch_slot) & READ_ALIGNMENT_MASK;
                    noc.async_read(
                        s,
                        cb_scratch,
                        read_size,
                        {.page_id = page_id, .offset_bytes = page_offset},
                        {.offset_bytes = b * scratch_slot_size + byte_offsets[b]});
                }
                noc.async_read_barrier();
                for (uint32_t b = 0; b < batch; ++b) {
                    // One reserve for all ratio pages: one semaphore check instead of ratio.
                    cb.reserve_back(ratio);
                    uint32_t cb_base = cb.get_write_ptr();
                    uint16_t* src_ptr =
                        reinterpret_cast<uint16_t*>(scratch_cpu + b * scratch_slot_size + byte_offsets[b]);
                    // When new_stick_size is 16B-aligned (cb_page_bytes == new_stick_size), the ratio destination
                    // pages and the source are one contiguous block of ratio*new_half uint16, so it is copied as
                    // uint64 words when both ends are 8B-aligned; otherwise each page is repacked per element.
                    if (cb_page_bytes == new_stick_size && (reinterpret_cast<uintptr_t>(src_ptr) & WORD_MASK) == 0 &&
                        (cb_base & WORD_MASK) == 0) {
                        const uint32_t n16 = ratio * new_half;     // total uint16 elems
                        const uint32_t n64 = n16 >> 2;             // full uint64 words
                        uint64_t* d64 = reinterpret_cast<uint64_t*>(cb_base);
                        const uint64_t* s64 = reinterpret_cast<const uint64_t*>(src_ptr);
                        for (uint32_t w = 0; w < n64; ++w) {
                            d64[w] = s64[w];
                        }
                        uint16_t* d16 = reinterpret_cast<uint16_t*>(cb_base);
                        for (uint32_t w = n64 << 2; w < n16; ++w) {
                            d16[w] = src_ptr[w];
                        }
                    } else {
                        for (uint32_t r = 0; r < ratio; ++r) {
                            uint16_t* dst_ptr = reinterpret_cast<uint16_t*>(cb_base + r * cb_page_bytes);
                            uint32_t off = r * new_half;
                            for (uint32_t w = 0; w < new_half; ++w) {
                                dst_ptr[w] = src_ptr[off + w];
                            }
                        }
                    }
                    drain_halfword_stores(
                        cb_base + (ratio - 1) * cb_page_bytes + new_stick_size - 2, src_ptr[ratio * new_half - 1]);
                    cb.push_back(ratio);
                }
                i_stick += batch;
                remaining -= batch;
            }
        } else {
            // new >= old: ratio old sticks pack into one new stick.
            const uint32_t old_half = old_stick_size / 2;
            uint16_t last_value = 0;
            for (uint32_t iter = 0; iter < num_reads; ++iter) {
                cb.reserve_back(1);
                uint16_t* cb_dst = reinterpret_cast<uint16_t*>(cb.get_write_ptr());
                uint32_t dst_off = 0;
                uint32_t spr = sticks_per_read;
                uint32_t done = 0;
                while (done < spr) {
                    uint32_t batch = ((spr - done) < NABATCH) ? (spr - done) : NABATCH;
                    uint32_t byte_offsets[NABATCH];
                    for (uint32_t b = 0; b < batch; ++b) {
                        uint64_t noc_addr = s.get_noc_addr(i_stick + b, 0, noc.get_noc_id());
                        uint32_t scratch_slot = scratch_addr + b * scratch_slot_size;
                        byte_offsets[b] = (noc_addr - scratch_slot) & READ_ALIGNMENT_MASK;
                        noc.async_read(
                            s,
                            cb_scratch,
                            read_size,
                            {.page_id = i_stick + b, .offset_bytes = 0},
                            {.offset_bytes = b * scratch_slot_size + byte_offsets[b]});
                    }
                    noc.async_read_barrier();
                    for (uint32_t b = 0; b < batch; ++b) {
                        uint16_t* src_ptr =
                            reinterpret_cast<uint16_t*>(scratch_cpu + b * scratch_slot_size + byte_offsets[b]);
                        for (uint32_t w = 0; w < old_half; ++w) {
                            cb_dst[dst_off + w] = src_ptr[w];
                        }
                        last_value = src_ptr[old_half - 1];
                        dst_off += old_half;
                    }
                    i_stick += batch;
                    done += batch;
                }
                drain_halfword_stores(
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(cb_dst + dst_off - 1)), last_value);
                cb.push_back(1);
            }
        }
    }
#endif
}
