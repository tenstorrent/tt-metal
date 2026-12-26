// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Included in cascade_sample. For ordered BF16 keys the negative band
// [-63.75, -2^-10] and positive band [2^-10, 63.75] have 2,048 keys each.
// Each worker owns 64 adjacent keys and receives its column of counts
// from all 64 workers. The interval between the bands is reduced exactly
// as a single extra mass. Boundaries in that interval or logits outside
// the two outer limits revert to ordinary full-vocabulary radix sampling.
static_assert(N == 2048);
static_assert(__builtin_offsetof(Scratch, counts) % 32 == 0);

inline uint32_t first_key(uint32_t core) { return (core < 32 ? 0x3d80 : 0xba80) + (core & 31) * 64; }

inline void counted_threshold(uint32_t core, volatile Scratch* s, int32_t max_q, uint32_t scale, uint32_t p) {
    for (uint32_t i = 0; i < 4096; ++i) {
        s->counts[i] = 0;
    }
    uint64_t middle = 0;
    const uint32_t peak = s->result.key;
    uint32_t outside = 0, peak_ties = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t key = s->keys[i];
        const uint32_t idx = key - (key & 32768 ? 0xba80 : 0x3d80);
        if (idx < 2048) {
            const uint32_t bin = idx + ((key >> 15) * 2048);
            s->counts[bin] = s->counts[bin] + 1;
        } else {
            outside |= (key < 0x3d80 || key >= 0xc280);
            if (key == peak) {
                ++peak_ties;
            } else {
                middle += weight(key, max_q, scale, s->lut);
            }
        }
    }
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t dest = (core + i) & 63;
        noc_async_write(addr(&s->counts[dest * 64]), peer(dest, addr(s->merged[core])), 128);
    }
    barrier(core);

    const uint32_t base = first_key(core);
    uint64_t mass = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t n = 0;
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 64; ++j) {
            n += reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s->merged[j])[i];
        }
        const uint64_t part = n ? n * weight(base + i, max_q, scale, s->lut) : 0;
        s->hist[i] = part;
        mass += part;
    }

    s->here.mass = mass;
    // Each exact maximum always contributes one unit of Q40,
    // including when the maximum itself lies outside the two bands.
    s->here.tied = middle + (uint64_t(peak_ties) << 40);
    s->here.count = outside;
    s->here.token = peak_ties;
    send_root(core, s);
    if (!core) {
        uint64_t total = 0, gap = 0;
        uint32_t multiplicity = 0;
        for (uint32_t j = 0; j < 64; ++j) {
            total += s->peers[j].mass;
            gap += s->peers[j].tied;
            outside |= s->peers[j].count;
            multiplicity += s->peers[j].token;
        }
        uint64_t need = threshold(total + gap, p);
        s->result.key = 0;  // General radix path
        s->result.mass = 0;
#ifdef FAST_PEAK
        if (need <= (uint64_t(1) << 40)) {
            s->result.key = 65536;
        }
#endif
        if (!s->result.key && need <= (uint64_t(multiplicity) << 40)) {
            s->result.key = peak;
            s->result.mass = need;
        }
        if (!outside && !s->result.key) {
            for (int j = 63; j >= 0; --j) {
                if (j == 31) {
                    if (need <= gap) {
                        break;
                    }
                    need -= gap;
                }
                const uint64_t part = s->peers[j].mass;
                if (part < need) {
                    need -= part;
                    continue;
                }
                // Peers retain their complete histograms through broadcast.
                noc_async_read(peer(j, addr(s->hist)), addr(s->merged[0]), 512);
                noc_async_read_barrier();
                for (int i = 63; i >= 0; --i) {
                    const uint64_t value = s->merged[0][i];
                    if (value >= need) {
                        s->result.key = first_key(j) + i;
                        s->result.mass = need;
                        break;
                    }
                    need -= value;
                }
                break;
            }
        }
    }
    broadcast(core, s);
}
