// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Each worker keeps k scores (a min-heap) and remembers the complete
// occurrence list of every score still eligible to become the final kth.
// The local kth score only rises. Anything lower can never win globally.
inline void replace_min(Words heap, u32 k, u32 score_key) {
    u32 pos = 1;
    while (2 * pos <= k) {
        u32 child = 2 * pos;
        if (child < k && heap[child + 1] < heap[child]) {
            ++child;
        }
        if (heap[child] >= score_key) {
            break;
        }
        heap[pos] = heap[child];
        pos = child;
    }
    heap[pos] = score_key;
}

// Two independent magnitude comparisons per 32-bit add. Each lane is
// at most 0x7fff before adding the bias, so no carry can cross lanes.
// NaNs and positive infinity must always reach the scalar loop.
inline bool below_cut(LOCAL u16* row, u32 start, u32 end, u32 cut) {
    if (end - start < 16) {
        return false;
    }
    Words data = reinterpret_cast<Words>(row + 2 * start);
    constexpr u32 signs = 0x80008000;
    if (cut > 0x8000) {
        // All magnitudes strictly smaller than the positive cutoff.
        const u32 bias = (0x10000 - cut) * 0x10001u;
        u32 any = 0;
#pragma GCC unroll 8
        for (u32 j = 0; j < 8; ++j) {
            any |= (data[j] & ~signs) + bias;
        }
        return !(any & signs);
    }
    // All negative with magnitudes strictly larger than the cutoff
    // magnitude, including -inf but excluding negative NaNs.
    const u32 bias = (cut == 0x8000 ? 0x7fff : cut) * 0x10001u;
    u32 all = signs;
#pragma GCC unroll 8
    for (u32 j = 0; j < 8; ++j) {
        const u32 pair = data[j], mag = pair & ~signs;
        all &= pair & (mag + bias) & ~(mag + 0x007f007f);
    }
    return all == signs;
}

inline bool constant_face(LOCAL u16* row, u32 start, u32 raw) {
    Words data = reinterpret_cast<Words>(row + 2 * start);
    u32 diff = 0;
#pragma GCC unroll 8
    for (u32 j = 0; j < 8; ++j) {
        diff |= data[j] ^ (raw * 0x10001u);
    }
    return !diff;
}

inline void shortlist(LOCAL u16* row, u32 size, u32 k, Words heap, Words fine, LOCAL u16* links, Words dst) {
    for (u32 j = 1; j <= k; ++j) {
        heap[j] = 0;
    }
    // The minimum of any k valid values is a lower bound for the
    // local kth score. A tail sample also bounds work on rising inputs.
    u32 cut = size >= k ? 0xff7f : 0, bad = 0;
    for (u32 j = 0; j < k && cut; ++j) {
        const u32 s = key(at(row, size - 1 - j));
        if (s < 128 || s >= 0xff80) {
            cut = 0;
        } else if (s < cut) {
            cut = s;
        }
    }
    u32 root = 0;
    for (u32 start = 0; start < size; start += 16) {
        const u32 first = row[2 * start];
        if (size - start >= 16 && first == row[2 * start + 15] && constant_face(row, start, first)) {
            const u32 s = key(first);
            if (first == 0xff80 || (s >= 128 && s < cut)) {
                continue;
            }
            if (root && s == root) {
                const u32 w = fine[s];
                // Preserve the occurrence chain in ascending ID order.
                Words pairs = reinterpret_cast<Words>(links + start);
                pairs[0] = (start << 16) | (w >> 16);
#pragma GCC unroll 7
                for (u32 j = 1; j < 8; ++j) {
                    const u32 next = start + 2 * j;
                    pairs[j] = (next << 16) | (next - 1);
                }
                fine[s] = ((start + 15) << 16) + ((w & 65535) + 16);
                continue;
            }
        }
        if (below_cut(row, start, size, cut)) {
            continue;
        }
        for (u32 i = start; i < start + 16 && i < size; ++i) {
            const u32 raw = row[start + i];
            const u32 s = raw == 0x8000 ? 0x8000 : count_key(raw);
            if (s < 128 || s >= 0xff80) {
                bad |= s != 127;
                continue;
            }
            if (s < cut) {
                continue;
            }
            const u32 w = fine[s];
            links[i] = w >> 16;
            fine[s] = (i << 16) + ((w & 65535) + 1);
            if (s > root) {
                replace_min(heap, k, s);
                root = heap[1];
                if (root > cut) {
                    cut = root;
                }
            }
        }
    }
    // Sort only k elements; repeated scores need just one entry.
    u32 groups = 0, last = 0;
    for (u32 n = k; n > 0; --n) {
        const u32 s = heap[1];
        replace_min(heap, n - 1, heap[n]);
        if (s != last) {
            heap[n] = s;
            last = s;
            ++groups;
        } else {
            heap[n] = 0;
        }
    }
    dst[0] = bad;
    dst[1] = groups;
    u32 j = 2;
    for (u32 i = 1; i <= k; ++i) {
        const u32 s = heap[i];
        if (s) {
            dst[j++] = s;
            dst[j++] = fine[s];
        }
    }
}

// Merge descending lists, retaining partition order within every tie.
// Return this partition's packed (count,last) or zero when another owns
// the result. The caller follows links only when the draw needs them.
inline u32 merge_lists(Words src, Words tmp, Words cfg, u32 part, u32 k, u32 p_bits, u32 u, u32& ordinal) {
    Words cursors = tmp;
    Words items = tmp + parts;
    for (u32 j = 0; j < parts; ++j) {
        if (src[j * in_words]) {
            return 0;
        }
        cursors[j] = j * in_words + 2;
    }
    u32 used = 0, seen = 0, last = 0;
    u64 total = 0, w = 0;
    u32 best = 0;
    while (true) {
        u32 owner = 0, s = 0;
        for (u32 j = 0; j < parts; ++j) {
            const u32 v = src[cursors[j]];
            if (v > s) {
                s = v;
                owner = j;
            }
        }
        if (!s || (seen >= k && s != last)) {
            break;
        }
        if (!best) {
            best = s;
        }
        if (s != last) {
            w = adjusted(s, best, cfg);
        }
        if (!w) {
            break;
        }
        const u32 word = src[cursors[owner] + 1];
        cursors[owner] = cursors[owner] + 2;
        const u32 n = word & 65535;
        Words item = items + used * 4;
        item[0] = owner;
        item[1] = word;
        store64(item + 2, w);
        total += w * n;
        seen += n;
        ++used;
        last = s;
    }
    if (!used) {
        return 0;
    }
    u64 keep = total;
    for (int pass = p_bits ? 0 : 1; pass < 2; ++pass) {
        const u64 point = pass ? fraction(keep, u) : nucleus_index(total, p_bits);
        u64 target = point;
        for (u32 j = 0; j < used; ++j) {
            Words item = items + 4 * j;
            const u32 n = item[1] & 65535;
            w = load64(item + 2);
            if (target >= n * w) {
                target -= n * w;
                continue;
            }
            ordinal = copies(target, w, n);
            if (pass) {
                return item[0] == part ? item[1] : 0;
            }
            keep = point - target + (ordinal + 1) * w;
            break;
        }
    }
    return 0;
}
