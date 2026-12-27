// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Included in cascade_sample. For max_q in [24,128), floor(max-16)
// in BF16 is in [8,112). All ordered keys through this one have
// q16(key) <= max_q - 16*65536.
inline uint32_t tail_key(int32_t max_q) {
    const uint32_t delta = max_q - (16 << 16);
    const uint32_t shift = 12 + (delta >= (16 << 16)) + (delta >= (32 << 16)) + (delta >= (64 << 16));
    return 32768 + ((118 + shift) << 7) + (delta >> shift) - 128;
}

// 16*65536*94548 >= 23*2^32. Each skipped weight is at most
// 2^17 in Q40, even at the first entry of the exponential table.
// Charge this allowance to *every* key, then score the nearer keys
// in full. The resulting upper bound can only certify a singleton
// when the exact radix evaluation would have selected one as well.
inline bool certify_peak(uint32_t core, volatile Scratch* s, uint32_t best, int32_t max_q, uint32_t scale, uint32_t p) {
#ifdef LOGIT_CENTER
    static_assert(LOGIT_CENTER == 20 || LOGIT_CENTER == 24);
    constexpr int32_t minimum_peak = (24 - LOGIT_CENTER) << 16;
#else
    constexpr int32_t minimum_peak = 24 << 16;
#endif
    if (max_q < minimum_peak || max_q >= (128 << 16) || scale < 94548 || p > (1 << 24) * 63 / 64) {
        return false;
    }
#ifdef LOGIT_CENTER
    const uint32_t cut = max_q < (24 << 16) ? centered_tail_key(max_q) : tail_key(max_q);
#else
    const uint32_t cut = tail_key(max_q);
#endif
    uint64_t mass = uint64_t(N) << 17;
    if (best > cut) {
        for (uint32_t block = 0; block < N; block += span) {
            if (below(s, block, cut + 1)) {
                continue;
            }
            for (uint32_t i = block; i < block + span; ++i) {
                const uint32_t key = s->keys[i];
                if (key > cut) {
                    mass += weight(key, max_q, scale, s->lut);
                }
            }
        }
    }
    s->here.mass = mass;
    send_root(core, s);
    if (!core) {
        uint64_t bound = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            bound += s->peers[i].mass;
        }
#ifdef SHARD_VOCAB
        s->result.mass = bound;
        const uint32_t base = exchange(1, &s->result, sizeof(Packet));
        bound = 0;
        for (uint32_t rank = 0; rank < 4; ++rank) {
            bound += reinterpret_cast<volatile tt_l1_ptr Packet*>(base + 512 * rank)->mass;
        }
#endif
        s->result.count = threshold(bound, p) <= (uint64_t(1) << 40);
    }
    broadcast(core, s);
    return s->result.count;
}
