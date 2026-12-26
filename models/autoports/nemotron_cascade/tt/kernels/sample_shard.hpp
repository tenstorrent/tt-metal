// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Included inside cascade_sample. All functions below run on logical worker
// (0,0). A sender can only enter phase k+2 once every receiver has sent k+1,
// which implies it consumed k and zeroed that phase's semaphore.
inline void command_sender(uint32_t sem, uint32_t inc) {
    const uint32_t helper = get_arg_val<uint32_t>(16 + lane);
    noc_semaphore_inc(get_noc_addr(helper & 255, helper >> 8, get_semaphore(sem)), inc);
}

inline uint32_t exchange(uint32_t phase, const volatile void* packet, uint32_t bytes) {
    const uint32_t helper = get_arg_val<uint32_t>(16 + lane);
    const uint32_t rank = get_arg_val<uint32_t>(18);
    // Recycle a pair of mailboxes per lane. The sender cannot reach
    // phase k+2 until all ranks have consumed phase k. Count actual
    // packets across rows, including greedy and early-exit draws.
#if (BATCH_SIZE > 2 || defined(BOUND_SUM))
    auto* state = reinterpret_cast<volatile tt_l1_ptr Scratch*>(get_write_ptr(1 - lane));
    phase = state->sequence;
    state->sequence = phase + 1;
    noc_inline_dw_write(get_noc_addr(helper & 255, helper >> 8, get_write_ptr(0) + 16384 + phase * 32), bytes);
#endif
    const uint32_t dst = get_arg_val<uint32_t>(6) + (BATCH_SIZE >= 2 ? phase % 2 : phase) * 2048;
    noc_async_write(addr(packet), get_noc_addr(helper & 255, helper >> 8, get_write_ptr(0) + phase * 512), bytes);
    noc_async_write(addr(packet), peer(0, dst + rank * 512), bytes);
    noc_async_write_barrier();
    command_sender(3, 1);
    auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(phase % 2 ? 19 : 7));
    noc_semaphore_wait(gate, 3);
    noc_semaphore_set(gate, 0);
    return dst;
}

inline void reduce_max(volatile Scratch* s) {
    const uint32_t base = exchange(0, &s->result, sizeof(Packet));
    uint32_t best = 0;
    for (uint32_t r = 0; r < 4; ++r) {
        auto* candidate = reinterpret_cast<volatile tt_l1_ptr Packet*>(base + 512 * r);
        if (candidate->key > best) {
            best = candidate->key;
            s->result.token = candidate->token;
        }
    }
    s->result.key = best;
}

inline void reduce_histogram(uint32_t pass, uint32_t bins, volatile Scratch* s) {
    for (uint32_t i = 0; i < bins; ++i) {
        s->hist[i] = s->peers[i].mass;
    }
    const uint32_t base = exchange(1 + pass, s->hist, bins * 8);
    auto* partials = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(base);
    for (uint32_t i = 0; i < bins; ++i) {
        s->peers[i].mass = partials[i] + partials[i + 64] + partials[i + 128] + partials[i + 192];
    }
}

// Resolve ties in ascending rank then ID order. Keep all Q40 masses and
// the 32-bit random draw identical to full-vocabulary sampling.
inline uint32_t rank_draw(volatile Scratch* s, uint64_t w, uint32_t& take, uint32_t random, uint64_t& target) {
    uint64_t local = 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        local += s->peers[i].mass;
        count += s->peers[i].count;
    }
    s->here.mass = local;
    s->here.count = count;
    const uint32_t base = exchange(4, &s->here, sizeof(Packet));
    uint64_t mass[4];
    uint32_t kept[4];
    uint64_t total = 0;
    for (uint32_t r = 0; r < 4; ++r) {
        auto* shard = reinterpret_cast<volatile tt_l1_ptr Packet*>(base + 512 * r);
        const uint32_t ties = shard->count;
        kept[r] = ties > take ? take : ties;
        take -= kept[r];
        mass[r] = shard->mass + kept[r] * w;
        total += mass[r];
    }
    target = fraction(total, random);
    uint32_t owner = 0;
    while (owner < 3 && target >= mass[owner]) {
        target -= mass[owner++];
    }
    take = kept[owner];
    return owner;
}
