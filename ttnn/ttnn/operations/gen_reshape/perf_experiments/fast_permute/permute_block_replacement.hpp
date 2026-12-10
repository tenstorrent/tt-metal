// Copy `words` 32-bit words L1 -> L1 with the CPU. Each batch of 4 loads issues before its 4 stores, so the loads'
// L1 latency overlaps instead of serializing load -> store per word (fast_permute bench: ~2.2x on 8-word runs).
FORCE_INLINE void copy_words(volatile tt_l1_ptr uint32_t* s, volatile tt_l1_ptr uint32_t* d, uint32_t words) {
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
}

// Copy `bytes` from L1 `src` to L1 `dst` with the CPU. kFixedWords > 0: exactly kFixedWords 32-bit words
// (word-aligned by construction). kFixedWords == 0: 32-bit words when src, dst and length allow, else 16-bit halves
// (kElem == 2 only), batched the same way.
template <uint32_t kElem, uint32_t kFixedWords = 0>
FORCE_INLINE void copy_run(uint32_t src, uint32_t dst, uint32_t bytes) {
    if (kFixedWords > 0 || kElem == 4 || ((src | dst | bytes) & 3) == 0) {
        copy_words(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst),
            kFixedWords > 0 ? kFixedWords : bytes >> 2);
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

// Execute a move plan: copies {src L1 addr, (image offset << 8) | bytes}. Each iteration loads the NEXT entry's pair
// before acting on the current one (reads one entry past the last: still the plan CB, value unused), so the list
// loads' L1 latency overlaps the copy.
//  - kFixedWords > 0 (face-row entries: 16/32/64 B, 16-B aligned at both ends): one local NoC L1->L1 write per
//    entry. The CPU only issues (no data loads/stores), so the cost is per entry, not per word: ~17 ns/entry for any
//    face-row size vs ~63 (bf16) / ~117 (fp32) ns for the word-by-word CPU copy. The issue is the internal
//    ncrisc_noc_write_with_state without the per-issue software counter update; the write counters advance once by
//    num_copies afterwards, so noc_async_write_barrier still waits for every ack (-> the image has landed before the
//    pad fill / exponent stores / store list run). Bypasses noc_async_write_one_packet_with_state: its per-issue
//    counter RMW (2 volatile L1 load+store) costs ~5 ns/entry (798 -> 616 ns on 37 bf16 entries).
//    noc_async_writes_flushed first: the previous block's writes may still source the image. No cache invalidate:
//    the CPU reads no staging bytes.
//  - kFixedWords == 0 (element runs): CPU copy_run, image fences as before.
template <uint32_t kElem, uint32_t kFixedWords>
FORCE_INLINE void permute_block(
    volatile tt_l1_ptr uint32_t* copies, uint32_t num_copies, uint32_t image_base, uint8_t noc) {
    if constexpr (kFixedWords > 0) {
        noc_async_writes_flushed(noc);
        noc_async_write_one_packet_set_state(get_noc_addr(0, noc), kFixedWords * 4, noc);
        uint32_t src = copies[0];
        uint32_t packed = copies[1];
        for (uint32_t i = 0; i < num_copies; ++i) {
            const uint32_t nsrc = copies[2 * i + 2];
            const uint32_t npacked = copies[2 * i + 3];
            if constexpr (noc_mode == DM_DEDICATED_NOC) {
                ncrisc_noc_write_with_state<noc_mode, false /*posted*/, false /*update_counter*/, true /*one_packet*/>(
                    noc, write_cmd_buf, src, image_base + (packed >> 8));
            } else {
                noc_async_write_one_packet_with_state(src, image_base + (packed >> 8), noc);
            }
            src = nsrc;
            packed = npacked;
        }
        if constexpr (noc_mode == DM_DEDICATED_NOC) {
            noc_nonposted_writes_num_issued[noc] += num_copies;
            noc_nonposted_writes_acked[noc] += num_copies;
        }
        noc_async_write_barrier(noc);
    } else {
        begin_image(noc);
        uint32_t last_byte = image_base;
        uint32_t src = copies[0];
        uint32_t packed = copies[1];
        for (uint32_t i = 0; i < num_copies; ++i) {
            const uint32_t nsrc = copies[2 * i + 2];
            const uint32_t npacked = copies[2 * i + 3];
            const uint32_t dst = image_base + (packed >> 8);
            const uint32_t bytes = packed & 0xFF;
            copy_run<kElem>(src, dst, bytes);
            last_byte = dst + bytes - 1;
            src = nsrc;
            packed = npacked;
        }
        fence_image(last_byte);
    }
}
