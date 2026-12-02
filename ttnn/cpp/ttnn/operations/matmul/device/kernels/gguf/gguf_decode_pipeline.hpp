// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute side of the GGUF weight pipeline, shared by the GGUF matmul kernels and other ops that take GGUF weights:
// pages into DEST (block-float codes at a forced exponent), the K-quant group step, the codebook lookups of the compute
// threads, and the K loop of one output tile with the pack thread's decode beside the math thread's matmul.

#pragma once

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/experimental/dest_srca_mm.h"
#include "api/compute/experimental/gguf_decode.h"
#include "experimental/ckernel_gguf_page.h"
#include "experimental/gguf_page.h"
#include "internal/tt-1xx/cache.h"

namespace gguf_pipeline {

// DEST tiles of the decode's two sets: decoded tile, its page in the next tile, scratch past the page. Block-float
// codes (MXFP4, NVFP4, IQ4_NL, IQ4_XS): the codes go to the 16-bit rows that the decoded tile's rows address
// (dest_srca_mm_page_unpack_codes). Set 0 decodes at tile 2 (codes in tile 1), set 1 at index 11, whose 32-bit rows
// are tile 7 and its codes' 16-bit rows lie in tile 5 (Dst32b row bit 9 is kept, ISA Dst.md Adj32), so that the next
// page's codes unpack and the current decode are in different halves of DEST, which one client uses at a time. Other
// formats: tiles 1-3 and 4-6. Tile 0 is free for the sum.
template <uint32_t fmt>
constexpr uint32_t out_of(const uint32_t set) {
    return ckernel::gguf::bfp_codes<fmt> ? (set ? 11 : 2) : (set ? 4 : 1);
}
template <uint32_t fmt>
constexpr uint32_t page_of(const uint32_t set) {
    return ckernel::gguf::bfp_codes<fmt> ? (set ? 12 : 3) : (set ? 5 : 2);
}

// MATH: hands DEST tile page to the unpacker for a page whose decoded tile is out (block-float codes: out's rows).
template <uint32_t fmt>
ALWI void page_post(const uint32_t page, const uint32_t out) {
    if constexpr (ckernel::gguf::bfp_codes<fmt>) {
        ckernel::dest_srca_mm_page_post_codes(page, out);
    } else {
        ckernel::dest_srca_mm_page_post(page);
    }
}

// UNPACK: the page at the front of cb_page into the posted DEST tiles; t is its K tile's index in the group
// (block-float codes: the scale words of a paired page are read from the page before it).
template <uint32_t fmt>
ALWI void page_unpack(const uint32_t cb_page, const uint32_t t) {
    if constexpr (ckernel::gguf::bfp_codes<fmt>) {
        constexpr ckernel::gguf::PageLayout L = ckernel::gguf::page_layout<static_cast<ckernel::gguf::Format>(fmt)>();
        ckernel::dest_srca_mm_page_unpack_codes(
            cb_page,
            0,
            ckernel::gguf::BFP_CODES,
            ckernel::gguf::BFP_CODE_EXP,
            L.scale_offset,
            ckernel::gguf::bfp_scale_words<fmt>(),
            experimental::gguf::paired_words_shift<static_cast<experimental::gguf::Format>(fmt)>(t));
    } else {
        ckernel::dest_srca_mm_page_unpack(cb_page, 0);
    }
}

// The page at the front of cb_page into DEST, as page_post, page_unpack and the wait for the copy.
template <uint32_t fmt>
ALWI void page_to_dest(const uint32_t cb_page, const uint32_t page, const uint32_t out, const uint32_t t) {
    page_post<fmt>(page, out);
    page_unpack<fmt>(cb_page, t);
    ckernel::dest_srca_mm_page_wait(cb_page, page);
}

// The K-quant group step before tile t of a group decoded at set 0's tiles, into both sets (Q4_K, Q5_K, Q3_K, Q2_K);
// nothing for the other formats. A group starts in set 0.
template <uint32_t fmt, ckernel::GgufDecodeThread thr>
ALWI void group_step(const uint32_t t) {
    if constexpr (ckernel::gguf::group_scales<fmt>) {
        if (t == 0) {
            ckernel::gguf_decode_group<fmt, thr, int(out_of<fmt>(1)) - int(out_of<fmt>(0))>(out_of<fmt>(0));
        }
    }
}

// Codebook formats: a page's level codes are table lookups of its index words, in `parts` equal parts. The reader and
// the writer look up the first `reader` + `writer` parts before the page reaches cb_page. The rest go to the compute
// threads: the math thread takes the next `math`, the unpack thread the next `unpack`, and the pack thread the rest.
// Expanded pages hold their level codes: no lookups.
struct LookupSplit {
    uint32_t parts = 1, reader = 1, writer = 0, math = 0, unpack = 0;
    bool expanded = false;
};

// A compute thread's level table of a codebook format, shared by every CodebookLookups of the format: in the thread's
// local data memory when it has at most 1 KiB (local_level_table), else in L1.
template <experimental::gguf::Format FMT>
struct CodebookTable {
    static constexpr bool kLocal = experimental::gguf::table_entries<FMT>() * 2 <= 1024;
    static inline const std::uint16_t* local = nullptr;
    static void load() {
        if constexpr (kLocal) {
            if (local == nullptr) {
                alignas(4) static std::uint16_t copy[experimental::gguf::table_entries<FMT>()];
                local = experimental::gguf::local_level_table<FMT>(copy);
            }
        }
    }
    static const std::uint16_t* get() {
        if constexpr (kLocal) {
            return local;
        } else {
            return experimental::gguf::level_table<FMT>();
        }
    }
};

// Index-word parts [B, E) of `parts` of the codebook page at L1 byte address `page`: one copy per format and split,
// whichever CodebookLookups calls it.
template <experimental::gguf::Format FMT, uint32_t B, uint32_t parts, uint32_t E>
__attribute__((noinline)) void lookup_page_parts(const uint32_t page) {
    const auto* indices = reinterpret_cast<const uint32_t*>(page + experimental::gguf::index_offset<FMT>());
    experimental::gguf::lookup_grid<FMT>(
        indices, CodebookTable<FMT>::get(), reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page), B, parts, E);
}

// The compute threads' lookups of a LookupSplit. Math and pack run up to kLookAhead pages ahead of the decode and
// publish their counts of pages done in cb_sync; the unpack thread waits for both counts, as cb_wait_front waits for
// tiles, before it unpacks a page. Math and pack wait only for the reader's pages, so the waits form no cycle.
template <
    uint32_t fmt,
    LookupSplit S = LookupSplit{},
    uint32_t cb_page = tt::CBIndex::c_0,
    uint32_t cb_sync = tt::CBIndex::c_3>
class CodebookLookups {
    static constexpr auto FMT = static_cast<experimental::gguf::Format>(fmt);
    static constexpr uint32_t kLookAhead = 2;
    static constexpr uint32_t kParts = S.parts;
    static constexpr uint32_t kMathBegin = S.reader + S.writer;
    static constexpr uint32_t kUnpackBegin = kMathBegin + S.math;
    static constexpr uint32_t kPackBegin = kUnpackBegin + S.unpack;
    static constexpr bool kOn = experimental::gguf::is_codebook<FMT>() && !S.expanded;
    static constexpr bool kMath = kOn && S.math > 0;
    static constexpr bool kUnpack = kOn && S.unpack > 0;
    static constexpr bool kPack = kOn && kPackBegin < kParts;
    static_assert(
        !kOn || ckernel::gguf::page_layout<static_cast<ckernel::gguf::Format>(fmt)>().page_tiles == 1,
        "one K tile per page");
    static_assert(!kOn || kPackBegin <= kParts, "lookup parts");
    static_assert(
        !kOn || (FMT == experimental::gguf::Format::IQ3_S || FMT == experimental::gguf::Format::IQ3_XXS ? 64 : 32) %
                        (4 * kParts) ==
                    0,
        "lookup parts of a multiple of 4 index words");
    // cb_sync's words: the pack thread's count at 0 and the math thread's at 4 (separate cache lines), then cb_page's
    // read pointer, limit, size and page size (from the unpack thread, as the math thread has no circular buffer
    // interfaces) and cb_page's acked count before the first page.
    static constexpr uint32_t kPackCount = 0, kMathCount = 4, kGeometry = 8;

    // Index-word parts [B, E) of the page at L1 byte address `page`.
    template <uint32_t B, uint32_t E>
    static void lookup_parts(const uint32_t page) {
        lookup_page_parts<FMT, B, kParts, E>(page);
    }
    volatile tt_l1_ptr uint32_t* sync_ = nullptr;
    uint32_t total_pages_ = 0;                            // pages of this core's K work
    uint32_t done_ = 0;                                   // math, pack: pages looked up; unpack: pages entered
    uint32_t tiles_ = 0;                                  // tiles decoded
    uint32_t ptr_ = 0, limit_ = 0, size_ = 0, step_ = 0;  // math, pack: cb_page's next page to look up
    uint16_t acked0_ = 0;

    static void wait_min(volatile tt_l1_ptr uint32_t* count, const uint32_t n) {
        do {
            invalidate_l1_cache();
        } while (*count < n);
    }

    // Pages up to the count `target` looked up by this thread: parts [B, E).
    template <uint32_t B, uint32_t E>
    void run(uint32_t target, const uint32_t count_word) {
        target = target < total_pages_ ? target : total_pages_;
        while (done_ < target) {
            // The page's arrival in cb_page, tested as cb_wait_front tests it.
            const uint16_t want = static_cast<uint16_t>(acked0_ + done_ + 1);
            while (static_cast<int16_t>(static_cast<uint16_t>(*get_cb_tiles_received_ptr(cb_page)) - want) < 0) {
            }
            invalidate_l1_cache();
            lookup_parts<B, E>(ptr_ << cb_addr_shift);
            asm volatile("fence" ::: "memory");  // the levels are in L1 before the count
            sync_[count_word] = ++done_;
            ptr_ += step_;
            if (ptr_ >= limit_) {
                ptr_ -= size_;
            }
        }
    }

    void receive_geometry(const uint32_t sync_addr) {
        sync_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_addr);
        invalidate_l1_cache();
        ptr_ = sync_[kGeometry];
        limit_ = sync_[kGeometry + 1];
        size_ = sync_[kGeometry + 2];
        step_ = sync_[kGeometry + 3];
        acked0_ = static_cast<uint16_t>(sync_[kGeometry + 4]);
    }

public:
    // Before the first page; total_pages() returns the count of pages of this core's work.
    template <class TotalPages>
    void start(TotalPages&& total_pages) {
        if constexpr (kOn) {
            CodebookTable<FMT>::load();
        }
        if constexpr (kMath || kPack) {
            total_pages_ = total_pages();
            UNPACK(({
                const uint32_t sync_addr = get_local_cb_interface(cb_sync).fifo_rd_ptr << cb_addr_shift;
                sync_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_addr);
                sync_[kPackCount] = 0;
                sync_[kMathCount] = 0;
                sync_[kGeometry] = get_local_cb_interface(cb_page).fifo_rd_ptr;
                sync_[kGeometry + 1] = get_local_cb_interface(cb_page).fifo_limit;
                sync_[kGeometry + 2] = get_local_cb_interface(cb_page).fifo_size;
                sync_[kGeometry + 3] = get_local_cb_interface(cb_page).fifo_page_size;
                sync_[kGeometry + 4] = *get_cb_tiles_acked_ptr(cb_page);
                asm volatile("fence" ::: "memory");
                if constexpr (kMath) {
                    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, sync_addr);
                }
                if constexpr (kPack) {
                    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, sync_addr);
                }
            }));
            MATH(({
                if constexpr (kMath) {
                    receive_geometry(ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId));
                }
            }));
            PACK(({
                if constexpr (kPack) {
                    receive_geometry(ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId));
                }
            }));
        }
    }

    // Pages of further work after start: an op that interleaves page streams starts with none and adds each pass's
    // pages before the pass, so that no thread looks ahead into a pass whose pages wait behind another stream.
    void extend(const uint32_t pages) {
        if constexpr (kMath || kPack) {
            total_pages_ += pages;
        }
    }

    // A segment's first page is in cb_page.
    void segment_start() {
        PACK(({
            if constexpr (kPack) {
                run<kPackBegin, kParts>(tiles_ + kLookAhead, kPackCount);
            }
        }));
        MATH(({
            if constexpr (kMath) {
                run<kMathBegin, kUnpackBegin>(tiles_ + kLookAhead, kMathCount);
            }
        }));
    }

    // The pack thread decoded a tile.
    void tile_decoded() {
        if constexpr (kOn) {
            tiles_++;
        }
        PACK(({
            if constexpr (kPack) {
                run<kPackBegin, kParts>(tiles_ + kLookAhead, kPackCount);
            }
        }));
    }

    // The math thread multiplied a tile.
    void matmul_done() {
        MATH(({
            if constexpr (kMath) {
                run<kMathBegin, kUnpackBegin>(tiles_ + kLookAhead, kMathCount);
            }
        }));
    }

    // The page at cb_page's front is complete before the unpack thread unpacks it.
    void before_unpack() {
        UNPACK(({
            if constexpr (kOn) {
                done_++;
            }
            if constexpr (kUnpack) {
                invalidate_l1_cache();
                lookup_parts<kUnpackBegin, kPackBegin>(get_local_cb_interface(cb_page).fifo_rd_ptr << cb_addr_shift);
                asm volatile("fence" ::: "memory");
            }
            if constexpr (kPack) {
                wait_min(sync_ + kPackCount, done_);
            }
            if constexpr (kMath) {
                wait_min(sync_ + kMathCount, done_);
            }
        }));
    }
};

// Sets up the decode on the pack thread beside dest_srca_mm (in0_cb x DEST); gguf_decode_overlap_init sets up the
// semaphores of decode_matmul once before.
template <uint32_t fmt, uint32_t in0_rows = 32>
ALWI void decode_matmul_init(const uint32_t in0_cb, const uint32_t page_cb) {
    ckernel::gguf_decode_init<fmt, ckernel::GgufDecodeThread::Pack>();
    ckernel::dest_srca_mm_init<in0_rows>(in0_cb, page_cb);
}

// One output tile's K tiles [k0, k1) after tile_regs_acquire: DEST tile 0 += in0 tiles . the decoded weight tiles, in
// order. Per K tile the pack thread decodes the weight tile on its SFPU from the page at cb_page's front while the math
// thread multiplies the tile before (protocol: gguf_decode_overlap_*, gguf_decode.h). k0 starts a K group; the pages of
// [k0, k1) are consumed. K tile kt's in0 tile is tile kt - k_first of cb_in0, which holds k_tiles of them, waited for
// in chunks of `chunk` (in0_ready: the tiles waited for so far, kept across calls).
// Per thread: math: ZEROACC revert, page posts and waits, PAGE / BODY posts, TILE waits, matmuls; unpack: pages and in0
// tiles; pack: zeroing tile 0, group steps, decodes (all of this SFPU work), PAGE waits, TILE posts. The math thread
// issues no SFPU work. flatten: the callees inline before the loop is optimized, which keeps its constants hoisted (an
// always_inline function alone does not).
template <uint32_t fmt, uint32_t in0_rows, uint32_t k_tiles, uint32_t chunk, uint32_t k_first, class Lookups>
inline __attribute__((always_inline, flatten)) void decode_matmul(
    const uint32_t cb_page,
    const uint32_t cb_in0,
    const uint32_t k0,
    const uint32_t k1,
    Lookups& lookups,
    uint32_t& in0_ready) {
    using namespace ckernel;
    constexpr gguf::PageLayout L = gguf::page_layout<static_cast<gguf::Format>(fmt)>();
    constexpr auto pack = GgufDecodeThread::Pack;
    gguf_decode_overlap_acquire();
    cb_wait_front(cb_page, 1);
    lookups.segment_start();
    lookups.before_unpack();
    page_to_dest<fmt>(cb_page, page_of<fmt>(0), out_of<fmt>(0), k0 % L.group_tiles);
    gguf_decode_overlap_page_ready();
    uint32_t set = 0;
    for (uint32_t kt = k0; kt < k1; kt++) {
        const uint32_t t = kt % L.group_tiles;
        const uint32_t out = out_of<fmt>(set);
        const uint32_t next_page = page_of<fmt>(set ^ 1);
        const bool next = kt + 1 < k1;
        gguf_decode_overlap_body_ready<fmt, false>();
        if (next) {
            page_post<fmt>(next_page, out_of<fmt>(set ^ 1));
        }
        gguf_decode_overlap_wait_page();
        if (kt == k0) {
            gguf_zero_tile<pack>(0);
        }
        group_step<fmt, pack>(t);
        // A tile two after one of its group decodes at the same DEST tiles: their params are in place.
        if constexpr (gguf_decode_params_per_group<fmt>) {
            if (t >= 2 && kt >= k0 + 2) {
                gguf_decode_tile<fmt, pack, true, false>(out, t);
            } else {
                gguf_decode_tile<fmt, pack>(out, t);
            }
        } else {
            gguf_decode_tile<fmt, pack>(out, t);
        }
        gguf_decode_overlap_tile_done();
        lookups.tile_decoded();
        const uint32_t in0 = kt - k_first;
        if (in0 >= in0_ready) {
            in0_ready = (in0 / chunk + 1) * chunk < k_tiles ? (in0 / chunk + 1) * chunk : k_tiles;
            cb_wait_front(cb_in0, in0_ready);
        }
        dest_srca_mm_unpack(cb_in0, in0);
        if (next) {
            if ((kt + 1) % L.page_tiles == 0) {
                cb_pop_front(cb_page, 1);
                cb_wait_front(cb_page, 1);
                lookups.before_unpack();
            }
            page_unpack<fmt>(cb_page, (kt + 1) % L.group_tiles);
            dest_srca_mm_page_wait(cb_page, next_page);
            gguf_decode_overlap_page_ready();
        }
        gguf_decode_overlap_body_ready<fmt, true>();
        gguf_decode_overlap_wait_tile();
        dest_srca_mm_math<in0_rows>(out, 0);
        lookups.matmul_done();
        set ^= 1;
    }
    cb_pop_front(cb_page, 1);
}

}  // namespace gguf_pipeline
