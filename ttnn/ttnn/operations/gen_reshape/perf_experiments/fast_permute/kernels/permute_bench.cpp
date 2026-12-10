// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// fast_permute bench: the gen_reshape image-path permute stage in isolation.
// One mover per RISC-V (both DM RISCs of one core, like the op's two movers): NoC-read a staging buffer and a
// copy list {src offset, (image offset << 8) | bytes}, rebase the list to absolute L1 addresses with the CPU (as the
// op's gather does), then REPS times: zone "pf.perm" = one permute variant into the image, and (outside the zone)
// write the image to DRAM + write barrier (the previous block's store; makes begin_image's flush realistic).
//
// Variants (CT arg kVariant), all at the same bytes / same result:
//   0 base   : the op's permute_block verbatim (volatile word-by-word copy, unroll 16).
//   1 batch  : per entry, all source words loaded into registers, then all stored (loads pipeline);
//              the next entry's {src, packed} pair is loaded before this entry's copy.
//   2 swp    : batch, software-pipelined one entry deep: entry i+1's words are loaded before entry i's are stored.
//   3 noc    : one local NoC L1->L1 write per entry (noc_async_write_one_packet_with_state to own core), fence =
//              write barrier. No CPU data copies. (Bypasses no helper: dataflow_api one-packet stateful write.)
//   4 noctrid: as noc, with a transaction id so the fence waits only for these writes (not the previous block's).
//   5 hybrid : NoC writes for the first kNocShare/8 of the entries, CPU batch for the rest, then barrier.
// No raw LLK: everything is dataflow_api or plain C++ loads/stores.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"

namespace {

FORCE_INLINE void begin_image(uint8_t noc) {
    noc_async_writes_flushed(noc);
    invalidate_l1_cache();
}

FORCE_INLINE void fence_image(uint32_t last_byte) {
    (void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last_byte & ~3u));
}

// ---------------- variant 0: baseline (verbatim from gen_reshape_permute.hpp) ----------------
template <uint32_t kElem, uint32_t kFixedWords = 0>
FORCE_INLINE void copy_run_base(uint32_t src, uint32_t dst, uint32_t bytes) {
    if (kFixedWords > 0 || kElem == 4 || ((src | dst | bytes) & 3) == 0) {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        if constexpr (kFixedWords > 0) {
#pragma GCC unroll 16
            for (uint32_t w = 0; w < kFixedWords; ++w) {
                d[w] = s[w];
            }
        } else {
            const uint32_t words = bytes / 4;
#pragma GCC unroll 1
            for (uint32_t w = 0; w < words; ++w) {
                d[w] = s[w];
            }
        }
    } else {
        volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        for (uint32_t w = 0; w < bytes / 2; ++w) {
            d[w] = s[w];
        }
    }
}

template <uint32_t kElem, uint32_t kFixedWords>
FORCE_INLINE void permute_base(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    begin_image(noc);
    uint32_t last_byte = image_base;
    for (uint32_t i = 0; i < num_copies; ++i) {
        const uint32_t src = copies[2 * i];
        const uint32_t packed = copies[2 * i + 1];
        const uint32_t dst = image_base + (packed >> 8);
        const uint32_t bytes = kFixedWords > 0 ? kFixedWords * 4 : packed & 0xFF;
        copy_run_base<kElem, kFixedWords>(src, dst, bytes);
        last_byte = dst + bytes - 1;
    }
    fence_image(last_byte);
}

// ---------------- variants 1/2: batched register copies ----------------
// N words: all loads first, then all stores. Volatile keeps the compiler from merging/reordering across the image
// fences; the hardware still overlaps the independent loads (the store of word k no longer waits for load k right
// after issuing it).
template <uint32_t N>
FORCE_INLINE void copy_words_batched(uint32_t src, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    uint32_t r[N];
#pragma GCC unroll 16
    for (uint32_t w = 0; w < N; ++w) {
        r[w] = s[w];
    }
#pragma GCC unroll 16
    for (uint32_t w = 0; w < N; ++w) {
        d[w] = r[w];
    }
}

// Variable-length copy (element runs): 32-bit words in batches of 4 when src, dst and length allow, else 16-bit
// halves in batches of 4.
template <uint32_t kElem>
FORCE_INLINE void copy_var_batched(uint32_t src, uint32_t dst, uint32_t bytes) {
    if (kElem == 4 || ((src | dst | bytes) & 3) == 0) {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        uint32_t words = bytes >> 2;
        while (words >= 4) {
            const uint32_t a = s[0], b = s[1], c = s[2], e = s[3];
            d[0] = a;
            d[1] = b;
            d[2] = c;
            d[3] = e;
            s += 4;
            d += 4;
            words -= 4;
        }
        if (words >= 2) {
            const uint32_t a = s[0], b = s[1];
            d[0] = a;
            d[1] = b;
            s += 2;
            d += 2;
            words -= 2;
        }
        if (words) {
            d[0] = s[0];
        }
    } else {
        volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        uint32_t halves = bytes >> 1;
        while (halves >= 4) {
            const uint16_t a = s[0], b = s[1], c = s[2], e = s[3];
            d[0] = a;
            d[1] = b;
            d[2] = c;
            d[3] = e;
            s += 4;
            d += 4;
            halves -= 4;
        }
        while (halves) {
            d[0] = s[0];
            ++s;
            ++d;
            --halves;
        }
    }
}

template <uint32_t kElem, uint32_t kFixedWords>
FORCE_INLINE void permute_batch(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    begin_image(noc);
    uint32_t last_byte = image_base;
    if (num_copies == 0) {
        fence_image(last_byte);
        return;
    }
    uint32_t src = copies[0];
    uint32_t packed = copies[1];
    for (uint32_t i = 0; i < num_copies; ++i) {
        // Prefetch the next entry's pair (the list has room for one entry past the end: read, unused).
        const uint32_t nsrc = copies[2 * i + 2];
        const uint32_t npacked = copies[2 * i + 3];
        const uint32_t dst = image_base + (packed >> 8);
        if constexpr (kFixedWords > 0) {
            copy_words_batched<kFixedWords>(src, dst);
            last_byte = dst + kFixedWords * 4 - 1;
        } else {
            const uint32_t bytes = packed & 0xFF;
            copy_var_batched<kElem>(src, dst, bytes);
            last_byte = dst + bytes - 1;
        }
        src = nsrc;
        packed = npacked;
    }
    fence_image(last_byte);
}

// Variant 6 (batch2): two entries per step: both entries' words loaded (2*kFixedWords <= 16 registers), then stored.
// The next pair's list words are loaded before this pair's copy.
template <uint32_t kElem, uint32_t kFixedWords>
FORCE_INLINE void permute_batch2(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    static_assert(kFixedWords > 0 && 2 * kFixedWords <= 16, "batch2: two fixed-size entries in registers");
    begin_image(noc);
    uint32_t last_byte = image_base;
    uint32_t i = 0;
    if (num_copies >= 2) {
        uint32_t s0 = copies[0], p0 = copies[1], s1 = copies[2], p1 = copies[3];
        for (; i + 2 <= num_copies; i += 2) {
            // Prefetch the next pair (list has room past the end: the slots read are valid L1, unused).
            const uint32_t ns0 = copies[2 * i + 4], np0 = copies[2 * i + 5];
            const uint32_t ns1 = copies[2 * i + 6], np1 = copies[2 * i + 7];
            volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s0);
            volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s1);
            uint32_t ra[kFixedWords], rb[kFixedWords];
#pragma GCC unroll 16
            for (uint32_t w = 0; w < kFixedWords; ++w) {
                ra[w] = a[w];
            }
#pragma GCC unroll 16
            for (uint32_t w = 0; w < kFixedWords; ++w) {
                rb[w] = b[w];
            }
            volatile tt_l1_ptr uint32_t* da = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + (p0 >> 8));
            volatile tt_l1_ptr uint32_t* db = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + (p1 >> 8));
#pragma GCC unroll 16
            for (uint32_t w = 0; w < kFixedWords; ++w) {
                da[w] = ra[w];
            }
#pragma GCC unroll 16
            for (uint32_t w = 0; w < kFixedWords; ++w) {
                db[w] = rb[w];
            }
            last_byte = image_base + (p1 >> 8) + kFixedWords * 4 - 1;
            s0 = ns0;
            p0 = np0;
            s1 = ns1;
            p1 = np1;
        }
    }
    if (i < num_copies) {
        const uint32_t dst = image_base + (copies[2 * i + 1] >> 8);
        copy_words_batched<kFixedWords>(copies[2 * i], dst);
        last_byte = dst + kFixedWords * 4 - 1;
    }
    fence_image(last_byte);
}

// Software-pipelined: entry i+1's words are in registers before entry i's stores (fixed-size only).
template <uint32_t kFixedWords>
FORCE_INLINE void permute_swp(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    static_assert(kFixedWords > 0 && kFixedWords <= 8, "swp: <= 8 words per entry (register budget)");
    begin_image(noc);
    uint32_t last_byte = image_base;
    if (num_copies == 0) {
        fence_image(last_byte);
        return;
    }
    uint32_t cur[kFixedWords];
    uint32_t packed = copies[1];
    {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(copies[0]);
#pragma GCC unroll 16
        for (uint32_t w = 0; w < kFixedWords; ++w) {
            cur[w] = s[w];
        }
    }
    for (uint32_t i = 0; i + 1 < num_copies; ++i) {
        const uint32_t nsrc = copies[2 * i + 2];
        const uint32_t npacked = copies[2 * i + 3];
        uint32_t nxt[kFixedWords];
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(nsrc);
#pragma GCC unroll 16
        for (uint32_t w = 0; w < kFixedWords; ++w) {
            nxt[w] = s[w];
        }
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + (packed >> 8));
#pragma GCC unroll 16
        for (uint32_t w = 0; w < kFixedWords; ++w) {
            d[w] = cur[w];
        }
#pragma GCC unroll 16
        for (uint32_t w = 0; w < kFixedWords; ++w) {
            cur[w] = nxt[w];
        }
        packed = npacked;
    }
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image_base + (packed >> 8));
#pragma GCC unroll 16
    for (uint32_t w = 0; w < kFixedWords; ++w) {
        d[w] = cur[w];
    }
    last_byte = image_base + (packed >> 8) + kFixedWords * 4 - 1;
    fence_image(last_byte);
}

// ---------------- variants 3/4/5: local NoC L1->L1 copies ----------------
template <uint32_t kBytes, bool kTrid, uint32_t kNocShare8>
FORCE_INLINE void permute_noc(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    constexpr uint32_t kTridId = 0xA;
    noc_async_writes_flushed(noc);  // the previous block's store has read the image
    const uint32_t n_noc = kNocShare8 >= 8 ? num_copies : (num_copies * kNocShare8) / 8;
    const uint64_t self = get_noc_addr(0, noc);
    if constexpr (kTrid) {
        noc_async_write_one_packet_with_trid_set_state(self, write_cmd_buf, noc);
    } else {
        noc_async_write_one_packet_set_state(self, kBytes, noc);
    }
    for (uint32_t i = 0; i < n_noc; ++i) {
        const uint32_t src = copies[2 * i];
        const uint32_t dst = image_base + (copies[2 * i + 1] >> 8);
        if constexpr (kTrid) {
            noc_async_write_one_packet_with_trid_with_state(src, dst, kBytes, kTridId, write_cmd_buf, noc);
        } else {
            noc_async_write_one_packet_with_state(src, dst, noc);
        }
    }
    if (n_noc < num_copies) {
        invalidate_l1_cache();
        uint32_t last_byte = image_base;
        for (uint32_t i = n_noc; i < num_copies; ++i) {
            const uint32_t dst = image_base + (copies[2 * i + 1] >> 8);
            copy_words_batched<kBytes / 4>(copies[2 * i], dst);
            last_byte = dst + kBytes - 1;
        }
        fence_image(last_byte);
    }
    if constexpr (kTrid) {
        noc_async_write_barrier_with_trid(kTridId, noc);
    } else {
        noc_async_write_barrier(noc);
    }
}

// Variant 7 (nocraw): variant 3 with the per-issue software counter updates hoisted: each issue is the raw
// ncrisc_noc_write_with_state<update_counter=false> (cmd-buf ready poll + 3 register writes) and the write counters
// advance once by n after the loop, so noc_async_write_barrier still waits for every ack. BELOW dataflow_api
// (internal ncrisc API); bypasses noc_async_write_one_packet_with_state, whose per-issue counter RMW costs ~2 L1
// load latencies on DM_DEDICATED_NOC.
template <uint32_t kBytes>
FORCE_INLINE void permute_nocraw(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    noc_async_writes_flushed(noc);
    noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kBytes, noc);
    const uint32_t* cp = const_cast<const uint32_t*>(copies);
    for (uint32_t i = 0; i < num_copies; ++i) {
        const uint32_t src = cp[2 * i];
        const uint32_t dst = image_base + (cp[2 * i + 1] >> 8);
        ncrisc_noc_write_with_state<noc_mode, false /*posted*/, false /*update_counter*/, true /*one_packet*/>(
            noc, write_cmd_buf, src, dst);
    }
    noc_nonposted_writes_num_issued[noc] += num_copies;
    noc_nonposted_writes_acked[noc] += num_copies;
    noc_async_write_barrier(noc);
}

// Variant 8 (nocraw_trid): variant 7 tagged with a transaction id; the fence waits only for this block's local
// writes (NIU per-trid outstanding count), not for the previous block's DRAM store acks. The tag is reset to 0 after
// the loop so the store's writes are untagged. No software counter update at all (the trid barrier is hardware).
template <uint32_t kBytes>
FORCE_INLINE void permute_nocraw_trid(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    constexpr uint32_t kTrid = 0xA;
    noc_async_writes_flushed(noc);
    noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kBytes, noc);
    ncrisc_noc_set_transaction_id(noc, write_cmd_buf, kTrid);
    const uint32_t* cp = const_cast<const uint32_t*>(copies);
    for (uint32_t i = 0; i < num_copies; ++i) {
        const uint32_t src = cp[2 * i];
        const uint32_t dst = image_base + (cp[2 * i + 1] >> 8);
        ncrisc_noc_write_with_state<noc_mode, false, false, true>(noc, write_cmd_buf, src, dst);
    }
    ncrisc_noc_set_transaction_id(noc, write_cmd_buf, 0);
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc, kTrid)) {
    }
}

// Variant 9 (interleave): even entries by raw NoC write, odd entries by CPU register copy, so the CPU copy fills the
// command buffer's busy time after each issue. Fence: CPU load_blocking + NoC write barrier (counters bulk-updated).
template <uint32_t kFixedWords>
FORCE_INLINE void permute_interleave(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    begin_image(noc);
    noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kFixedWords * 4, noc);
    const uint32_t* cp = const_cast<const uint32_t*>(copies);
    uint32_t last_byte = image_base;
    uint32_t n_noc = 0;
    uint32_t i = 0;
    for (; i + 2 <= num_copies; i += 2) {
        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
            noc, write_cmd_buf, cp[2 * i], image_base + (cp[2 * i + 1] >> 8));
        ++n_noc;
        const uint32_t dst = image_base + (cp[2 * i + 3] >> 8);
        copy_words_batched<kFixedWords>(cp[2 * i + 2], dst);
        last_byte = dst + kFixedWords * 4 - 1;
    }
    if (i < num_copies) {
        const uint32_t dst = image_base + (cp[2 * i + 1] >> 8);
        copy_words_batched<kFixedWords>(cp[2 * i], dst);
        last_byte = dst + kFixedWords * 4 - 1;
    }
    fence_image(last_byte);
    noc_nonposted_writes_num_issued[noc] += n_noc;
    noc_nonposted_writes_acked[noc] += n_noc;
    noc_async_write_barrier(noc);
}

// Variant 10 (nocraw_pf): variant 7 with the next entry's {src, packed} loaded before the current issue, so the list
// loads' L1 latency overlaps the command-buffer poll.
template <uint32_t kBytes>
FORCE_INLINE void permute_nocraw_pf(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    noc_async_writes_flushed(noc);
    noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kBytes, noc);
    volatile tt_l1_ptr uint32_t* cp = copies;
    uint32_t src = cp[0];
    uint32_t packed = cp[1];
    for (uint32_t i = 0; i < num_copies; ++i) {
        const uint32_t nsrc = cp[2 * i + 2];  // the list has valid slots past the end
        const uint32_t npacked = cp[2 * i + 3];
        ncrisc_noc_write_with_state<noc_mode, false, false, true>(noc, write_cmd_buf, src, image_base + (packed >> 8));
        src = nsrc;
        packed = npacked;
    }
    noc_nonposted_writes_num_issued[noc] += num_copies;
    noc_nonposted_writes_acked[noc] += num_copies;
    noc_async_write_barrier(noc);
}

// Variant 11 (noc_pf): dataflow_api only - noc_async_write_one_packet_with_state per entry (counters updated per
// issue) with the list prefetched one entry ahead; fence = noc_async_write_barrier.
template <uint32_t kBytes>
FORCE_INLINE void permute_noc_pf(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    noc_async_writes_flushed(noc);
    noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kBytes, noc);
    volatile tt_l1_ptr uint32_t* cp = copies;
    uint32_t src = cp[0];
    uint32_t packed = cp[1];
    for (uint32_t i = 0; i < num_copies; ++i) {
        const uint32_t nsrc = cp[2 * i + 2];
        const uint32_t npacked = cp[2 * i + 3];
        noc_async_write_one_packet_with_state(src, image_base + (packed >> 8), noc);
        src = nsrc;
        packed = npacked;
    }
    noc_async_write_barrier(noc);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t kVariant = get_compile_time_arg_val(0);
    constexpr uint32_t kElem = get_compile_time_arg_val(1);
    constexpr uint32_t kFixedWords = get_compile_time_arg_val(2);  // 0: variable-length entries
    constexpr uint32_t kReps = get_compile_time_arg_val(3);
    constexpr uint32_t kStageBytes = get_compile_time_arg_val(4);
    constexpr uint32_t kListBytes = get_compile_time_arg_val(5);
    constexpr uint32_t kImageBytes = get_compile_time_arg_val(6);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(7);
    constexpr uint32_t cb_list = get_compile_time_arg_val(8);
    constexpr uint32_t cb_image = get_compile_time_arg_val(9);
    constexpr uint32_t kNocShare8 = get_compile_time_arg_val(10);
    constexpr bool kStoreBarrier = get_compile_time_arg_val(11) != 0;  // 0: the op's order (no barrier per store)
    constexpr auto stage_args = TensorAccessorArgs<12>();
    constexpr auto list_args = TensorAccessorArgs<stage_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();

    const uint32_t stage_addr = get_arg_val<uint32_t>(0);
    const uint32_t list_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t page = get_arg_val<uint32_t>(3);  // this mover's row of each tensor
    const uint32_t num_copies = get_arg_val<uint32_t>(4);

    const uint8_t noc = noc_index;
    const auto stage_t = TensorAccessor(stage_args, stage_addr, kStageBytes);
    const auto list_t = TensorAccessor(list_args, list_addr, kListBytes);
    const auto out_t = TensorAccessor(out_args, out_addr, kImageBytes);

    const uint32_t stage_base = get_write_ptr(cb_stage);
    const uint32_t list_base = get_write_ptr(cb_list);
    const uint32_t image_base = get_write_ptr(cb_image);
    noc_async_read(stage_t.get_noc_addr(page), stage_base, kStageBytes, noc);
    noc_async_read(list_t.get_noc_addr(page), list_base, kListBytes, noc);
    noc_async_read_barrier(noc);

    // Rebase the list's sources to absolute L1 addresses (CPU-written, like the op's gather).
    volatile tt_l1_ptr uint32_t* copies = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_base);
    for (uint32_t i = 0; i < num_copies; ++i) {
        copies[2 * i] = stage_base + copies[2 * i];
    }
    for (uint32_t k = 0; k < 4; ++k) {  // the prefetch slots past the end: valid addresses
        copies[2 * (num_copies + k)] = stage_base;
        copies[2 * (num_copies + k) + 1] = 0;
    }

    for (uint32_t rep = 0; rep < kReps; ++rep) {
        {
            DeviceZoneScopedN("pf.perm");
            if constexpr (kVariant == 0) {
                permute_base<kElem, kFixedWords>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 1) {
                permute_batch<kElem, kFixedWords>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 2) {
                permute_swp<kFixedWords>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 3) {
                permute_noc<kFixedWords * 4, false, 8>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 4) {
                permute_noc<kFixedWords * 4, true, 8>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 11) {
                permute_noc_pf<kFixedWords * 4>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 10) {
                permute_nocraw_pf<kFixedWords * 4>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 8) {
                permute_nocraw_trid<kFixedWords * 4>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 9) {
                permute_interleave<kFixedWords>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 7) {
                permute_nocraw<kFixedWords * 4>(copies, num_copies, image_base, noc);
            } else if constexpr (kVariant == 6) {
                if constexpr (2 * kFixedWords <= 16) {
                    permute_batch2<kElem, kFixedWords>(copies, num_copies, image_base, noc);
                } else {
                    permute_batch<kElem, kFixedWords>(copies, num_copies, image_base, noc);
                }
            } else {
                permute_noc<kFixedWords * 4, false, kNocShare8>(copies, num_copies, image_base, noc);
            }
        }
        // The block's store (outside the measured zone).
        noc_async_write(image_base, out_t.get_noc_addr(page), kImageBytes, noc);
        if constexpr (kStoreBarrier) {
            noc_async_write_barrier(noc);
        }
    }
    noc_async_write_barrier(noc);
}
