// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Width concat of three or more row-major inputs: assembles each output stick from all of its input sticks.
// A stick that fills its page and lands on a NOC-aligned output offset is read directly into the output DFB; any
// other is staged in scratch and copied in by RISC stores.
#include <tuple>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"
#if !defined(ARCH_QUASAR)
#include "ckernel.h"
#endif

constexpr uint32_t N_INPUTS = std::tuple_size_v<std::remove_cv_t<decltype(tensor::inputs)>>;
constexpr uint32_t BATCH = get_arg(args::batch);
constexpr uint32_t OUT_PAGE_SIZE = get_arg(args::out_page_size);
constexpr uint32_t SRC_NOC_ALIGNMENT = get_arg(args::src_noc_alignment);

// Each input carries its own accessor type (DRAM vs L1), so the one to read through is picked by walking the inputs.
template <uint32_t Index, typename Dst>
FORCE_INLINE void read_source_page(Noc& noc, Dst& dst, uint32_t input, uint32_t page_id, uint32_t dst_offset) {
    if constexpr (Index < N_INPUTS) {
        if (input == Index) {
            const auto accessor = TensorAccessor(std::get<Index>(tensor::inputs));
            noc.async_read(
                accessor, dst, accessor.get_aligned_page_size(), {.page_id = page_id}, {.offset_bytes = dst_offset});
        } else {
            read_source_page<Index + 1>(noc, dst, input, page_id, dst_offset);
        }
    }
}

void kernel_main() {
    uint32_t num_pages = get_arg(args::num_pages);
    uint32_t src_page = get_arg(args::start_id);
    const auto stick_bytes = get_arg(args::stick_bytes);
    const auto page_bytes = get_arg(args::page_bytes);

    Noc noc;
    DataflowBuffer out_cb(dfb::out);
    Scratchpad<uint8_t> scratch(scratch::scratch);
    const auto scratch_addr = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(scratch.local_mem()));

    while (num_pages > 0) {
        const uint32_t batch = num_pages < BATCH ? num_pages : BATCH;
        out_cb.reserve_back(batch);
        const uint32_t out_base = out_cb.get_write_ptr();

        // Address and width of the batch's final RISC store, 0 if it made none.
        uint32_t drain_addr = 0;
        bool drain_wide = false;

        for (uint32_t page = 0; page < batch; ++page) {
            uint32_t dst = out_base + page * OUT_PAGE_SIZE;
            uint32_t dst_offset = 0;

            for (uint32_t input = 0; input < N_INPUTS; ++input) {
                const uint32_t stick_size = stick_bytes[input];
                const uint32_t page_size = page_bytes[input];

                const uint32_t out_cb_offset = page * OUT_PAGE_SIZE + dst_offset;
                if (stick_size == page_size && (out_cb_offset % SRC_NOC_ALIGNMENT) == 0) {
                    read_source_page<0>(noc, out_cb, input, src_page + page, out_cb_offset);
                    dst_offset += stick_size;
                    continue;
                }

                read_source_page<0>(noc, scratch, input, src_page + page, 0);
                noc.async_read_barrier();
                const auto lock = scratch.scoped_lock(0, stick_size);
                // A word store needs a word-aligned destination; sticks are a multiple of 2 bytes, not of 4.
                const bool word_store = (dst_offset & 3U) == 0;
                if (word_store) {
                    CoreLocalMem<volatile uint32_t> src(scratch_addr);
                    CoreLocalMem<volatile uint32_t> target(dst + dst_offset);
                    const uint32_t words = stick_size / 4;
                    for (uint32_t word = 0; word < words; ++word) {
                        target[word] = src[word];
                    }
                    if ((stick_size & 2U) != 0) {
                        CoreLocalMem<volatile uint16_t> src_tail(scratch_addr);
                        CoreLocalMem<volatile uint16_t> target_tail(dst + dst_offset);
                        target_tail[words * 2] = src_tail[words * 2];
                    }
                } else {
                    CoreLocalMem<volatile uint16_t> src(scratch_addr);
                    CoreLocalMem<volatile uint16_t> target(dst + dst_offset);
                    for (uint32_t word = 0; word < stick_size / 2; ++word) {
                        target[word] = src[word];
                    }
                }
                const bool ends_on_word = word_store && (stick_size & 2U) == 0;
                drain_wide = ends_on_word;
                drain_addr = dst + dst_offset + stick_size - (ends_on_word ? sizeof(uint32_t) : sizeof(uint16_t));
                dst_offset += stick_size;
            }
        }

        noc.async_read_barrier();
        // Staged-copy drain: RISC stores can retire after push_back, so the consumer could read the page before
        // they land. Reading the last stored address back blocks until they have reached L1.
        // On Quasar the stores go through the uncached alias, which still needs a fence to order them before the push.
#if defined(ARCH_QUASAR)
        if (drain_addr != 0) {
            __asm__ __volatile__("fence" ::: "memory");
        }
#else
        if (drain_addr != 0) {
            if (drain_wide) {
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(drain_addr));
            } else {
                (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(drain_addr));
            }
        }
#endif
        out_cb.push_back(batch);
        src_page += batch;
        num_pages -= batch;
    }
}
