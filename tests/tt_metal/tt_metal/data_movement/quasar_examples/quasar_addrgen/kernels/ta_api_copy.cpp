// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TensorAccessor API coverage (TensorAccessorAddrgenApi): copies tensor src to tensor dst through a scratchpad that
// holds one slot per page, using one NoC/TensorAccessor API per mode, so each API's transfer address goes through
// tensor_accessor::detail::generated_noc_addr (on Quasar, the address-generator sequencer).
//   mode 0  pages() with no range (sharded: the whole tensor) / pages(0, num_pages) (interleaved)
//   mode 1  shard_pages(shard, start, end) in two halves per shard (sharded only)
//   mode 2  async_read / async_write<NocOptions::TXN_ID> to and from L1 (the generic paths, not the DFB overloads)
//   mode 3  inline_dw_write of one word per dst page (no read; the host checks the first word of every page)
//   mode 4  page-id async_read / async_write through accessors built with the tensor's page size, which isn't a
//           multiple of the bank alignment (interleaved only); the pages start past the first bank wrap, then jump back
//           to page 0
// Not covered here: the stateful set_*_state / *_with_state APIs (not supported on the address-generator path), and
// async_write_zeros (DRAM pages are addressed in software; local L1 is zeroed by the iDMA zero device).
//
// Compile-time args: mode, num_pages, page_size (the tensor's page size; only mode 4 uses it).
// Runtime args: report_addr -- 4 words: {hw, pushes, address requests, done marker} (hw and pushes in
// TT_TA_ADDRGEN_STATS builds; see internal/tensor/generated_noc_addr.h).

#include <type_traits>

#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t kDoneMarker = 0x600DD00Du;

// TensorAccessor(token) with an explicit page size: the token constructor always takes the aligned page size.
template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
auto accessor_with_page_size(tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>, uint32_t page_size) {
    constexpr uint32_t addr_word = ADDR_CRTA_OFFSET / sizeof(uint32_t);
    return TensorAccessor(
        TensorAccessorArgs<CTA_OFFSET, addr_word + 1>{},
        static_cast<size_t>(get_common_arg_val<uint32_t>(addr_word)),
        page_size);
}

template <uint32_t Mode, typename Token>
auto make_accessor(Token token, uint32_t page_size) {
    if constexpr (Mode == 4) {
        return accessor_with_page_size(token, page_size);
    } else {
        return TensorAccessor(token);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t mode = get_arg(args::mode);
    constexpr uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t report_addr = get_arg(args::report_addr);

    Noc noc;
    Scratchpad<uint32_t> pad(scratch::pad);
    constexpr uint32_t tensor_page_size = get_arg(args::page_size);
    const auto src_ta = make_accessor<mode>(tensor::src, tensor_page_size);
    const auto dst_ta = make_accessor<mode>(tensor::dst, tensor_page_size);
    const uint32_t page_size = src_ta.get_aligned_page_size();

    uint32_t requests = 0;  // address requests that went through generated_noc_addr
    // An iterator page: its own args types (empty offset), its page id picks the scratchpad slot.
    auto read = [&](const auto& page) {
        using Traits = noc_traits_t<std::decay_t<decltype(page)>>;
        noc.async_read(
            page, pad, page_size, typename Traits::src_args_type{}, {.offset_bytes = page.page_id() * page_size});
        ++requests;
    };
    auto write = [&](const auto& page) {
        using Traits = noc_traits_t<std::decay_t<decltype(page)>>;
        noc.async_write(
            pad, page, page_size, {.offset_bytes = page.page_id() * page_size}, typename Traits::dst_args_type{});
        ++requests;
    };

    // Generic lambda: the sharded-only branches compile only for a sharded accessor (a discarded `if constexpr`
    // branch is only skipped inside a template).
    auto run = [&](const auto& src, const auto& dst) {
        using TA = std::decay_t<decltype(src)>;
        constexpr bool kSharded = !TA::DSpec::is_interleaved;
        if constexpr (mode == 0) {
            if constexpr (kSharded) {
                for (const auto& page : src.pages()) {
                    read(page);
                }
                noc.async_read_barrier();
                for (const auto& page : dst.pages()) {
                    write(page);
                }
            } else {
                for (const auto& page : src.pages(0, num_pages)) {
                    read(page);
                }
                noc.async_read_barrier();
                for (const auto& page : dst.pages(0, num_pages)) {
                    write(page);
                }
            }
        } else if constexpr (mode == 1) {
            static_assert(kSharded, "shard_pages() needs a sharded tensor");
            const uint32_t volume = src.dspec().shard_volume();
            const uint32_t half = volume / 2;
            for (uint32_t shard = 0; shard < src.dspec().num_shards(); ++shard) {
                for (const auto& [start, end] : {std::pair{0u, half}, std::pair{half, volume}}) {
                    if (start == end) {
                        continue;
                    }
                    for (const auto& page : src.shard_pages(shard, start, end)) {
                        read(page);
                    }
                }
            }
            noc.async_read_barrier();
            for (uint32_t shard = 0; shard < dst.dspec().num_shards(); ++shard) {
                for (const auto& [start, end] : {std::pair{0u, half}, std::pair{half, volume}}) {
                    if (start == end) {
                        continue;
                    }
                    for (const auto& page : dst.shard_pages(shard, start, end)) {
                        write(page);
                    }
                }
            }
        } else if constexpr (mode == 2) {
            for (uint32_t p = 0; p < num_pages; ++p) {
                noc.async_read<NocOptions::TXN_ID>(
                    src, pad, page_size, {.page_id = p}, {.offset_bytes = p * page_size}, {.trid = 1});
                ++requests;
            }
            noc.async_read_barrier();
            for (uint32_t p = 0; p < num_pages; ++p) {
                noc.async_write<NocOptions::TXN_ID>(
                    pad, dst, page_size, {.offset_bytes = p * page_size}, {.page_id = p}, {.trid = 1});
                ++requests;
            }
        } else if constexpr (mode == 4) {
            static_assert(!kSharded, "the explicit page size mode is for interleaved tensors");
            // A bank holds the pages an aligned page apart, and so does the scratchpad.
            const uint32_t slot_size = src.get_bank_page_stride();
            // The host sizes the tensor to 2 * banks + 1 pages, so restart_page is past the first wrap: the sequences
            // start there, wrap, then jump back to page 0 and wrap again. Each page moves once into the zeroed dst, so
            // a page read or written at the wrong address leaves its row unwritten.
            constexpr uint32_t restart_page = (num_pages / 2) + 1;
            for (const auto& [first, last] : {std::pair{restart_page, num_pages}, std::pair{0u, restart_page}}) {
                for (uint32_t p = first; p < last; ++p) {
                    noc.async_read(src, pad, page_size, {.page_id = p}, {.offset_bytes = p * slot_size});
                    ++requests;
                }
            }
            noc.async_read_barrier();
            for (const auto& [first, last] : {std::pair{restart_page, num_pages}, std::pair{0u, restart_page}}) {
                for (uint32_t p = first; p < last; ++p) {
                    noc.async_write(pad, dst, page_size, {.offset_bytes = p * slot_size}, {.page_id = p});
                    ++requests;
                }
            }
        } else {
            static_assert(mode == 3, "unknown mode");
            for (uint32_t p = 0; p < num_pages; ++p) {
                noc.inline_dw_write<NocOptions::INLINE_L1>(dst, 0xD0D00000u | p, {.page_id = p});
                ++requests;
            }
        }
    };
    run(src_ta, dst_ta);
    noc.async_write_barrier();

    volatile tt_l1_ptr uint32_t* report =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(report_addr + MEM_L1_UNCACHED_BASE);
#if defined(TT_TA_ADDRGEN_STATS)
    report[0] = tensor_accessor::detail::transfer_stats.hw;
    report[1] = tensor_accessor::detail::transfer_stats.pushes;
#endif
    report[2] = requests;
    report[3] = kDoneMarker;
}
