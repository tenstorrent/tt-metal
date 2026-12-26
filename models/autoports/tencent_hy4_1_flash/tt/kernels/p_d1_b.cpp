// Prefill sparse attention, stage 1, BRISC (NoC 1): results to DRAM. See p_d.hpp.
#include "p_d.hpp"
// 128 fp32 values in 8 pieces of 16 -> the bytes of key k in a page-shaped buffer (four bfp8 tiles of [16 x 32]). To nearest; never a
// negative zero (0x80), which the unpacker reads as a huge number. zero: all bytes 0
void encode(const uint32_t* piece, uint32_t k, uint32_t pg, bool zero) {
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t tile = pg + (g >> 1) * 544, f = g & 1;
        volatile uint8_t *ex = reinterpret_cast<volatile uint8_t*>(tile + f * 16), *m = reinterpret_cast<volatile uint8_t*>(tile + 32 + f * 256 + k * 16);
        uint32_t x[16], top = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            x[i] = zero ? 0 : W32(piece[g])[i];
            const uint32_t e = x[i] >> 23 & 0xFF;
            if (e > top) top = e;
        }
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t e = x[i] >> 23 & 0xFF, d = top - e;
            uint32_t y = e == 0 || d > 7 ? 0 : (((x[i] & 0x7FFFFF) | 0x800000) + (1u << (16 + d))) >> (17 + d);
            if (y > 127) y = 127;
            m[i] = y ? y | (x[i] >> 31) << 7 : 0;
        }
        ex[k] = top;
    }
    (void)*reinterpret_cast<volatile uint8_t*>(pg + 3 * 544 + 16 + k);
}
void kernel_main() {
    const uint32_t B = carg(A_B), base = 0, chip = get_arg_val<uint32_t>(1);
    wait_ge(B + C_CHUNK, 1);
    const uint32_t start = chunk(B, 0), end = chunk(B, 1), slot = chunk(B, 2);
    const Me me(get_arg_val<uint32_t>(0));
    volatile uint16_t* pt = reinterpret_cast<volatile uint16_t*>(B + P_PT);
    auto place = [&](uint32_t token) { return (uint32_t)pt[(token >> 8) - (start >> 8)]; };
    if (me.k() || me.block() >= 0) {  // the chunk's columns of the slot's page table; DRAM reads: 64 B grid
        const uint32_t off = (start >> 8) * 2, lead = off & 63;
        noc_async_read(page(carg(A_PT), PTPAGE, slot, off - lead), B + P_PT, 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        pt += lead / 2;
    }
    if (me.k()) {
        const uint32_t r = me.k_row(), g0 = start / 4 + r * 8;
        pop(H_DONEK);
        for (uint32_t i = 0; i < 2; ++i) {  // this chip's groups: chip, chip + 4 of the row's 8
            const uint32_t in = chip + 4 * i, g = g0 + in, buf = B + P_PAGE + i * GROUP;
            if (g * 4 >= end) break;
            for (uint32_t p = 0; p < 36; ++p) noc_async_read(get_noc_addr(B + P_LN + (p >> 1) * T16 + ((in >> 2) * 2 + (p & 1)) * 512 + (in & 3) * 128), buf + p * 128, 128);
            noc_async_read_barrier();
            const uint32_t pg = place(g * 4) * 16 + (g >> 2 & 15);
            noc_async_write(buf, page(carg(A_LAT), GROUP, pg), GROUP);
        }
        pop(H_DONEK);
        invalidate_l1_cache();
        noc_async_write(B + P_HW, page(carg(A_HW), T32, r), T32);
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t in = chip + 4 * i, g = g0 + in, k = g >> 2 & 15, to = 99 + (r >> 3), pg = B + P_KEYPG;
            uint32_t piece[8];
            for (uint32_t p = 0; p < 8; ++p) piece[p] = B + P_PV + (p >> 1) * T32 + ((in >> 2) * 2 + (p & 1)) * 1024 + (in & 3) * 256;
            encode(piece, k, pg, g * 4 + 4 > end);
            for (uint32_t p = 0; p < 8; ++p) {
                const uint32_t t = (p >> 1) * 544, e = t + (p & 1) * 16 + k, d = t + 32 + (p & 1) * 256 + k * 16;
                noc_async_write(pg + e, at(to, B + P_KEYOUT + e), 1);
                noc_async_write(pg + d, at(to, B + P_KEYOUT + d), 16);
            }
            noc_async_write_barrier();  // before the count, and before the buffer's next use
            noc_semaphore_inc(at(to, B + C_KEY), 1);
        }
        // the unfinished group's token keys
        const uint32_t g = end / 4, in = g - g0;
        if ((end & 3) && in < 8 && (g & 3) == chip) {
            for (uint32_t t = 0; t < 4; ++t)
                for (uint32_t p = 0; p < 8; ++p) {
                    const uint32_t row = in * 4 + t;
                    noc_async_read(get_noc_addr(B + P_TK + (p >> 1) * T16 + ((row >> 4) * 2 + (p & 1)) * 512 + (row & 15) * 32), B + P_PAGE + 2 * GROUP + t * 256 + p * 32, 32);
                }
            noc_async_read_barrier();
            noc_async_write(B + P_PAGE + 2 * GROUP, page(carg(A_PART), PARTPAGE, carg(A_SUB) * 16 + slot), PARTPAGE);
        }
    }
    if (me.block() >= 0) {
        const uint32_t b = me.block(), n = umin(8, R - b * 8);
        for (uint32_t k = n * 2; k < 16; ++k) encode(nullptr, k, B + P_KEYOUT, true);
        wait_ge(B + C_KEY, base + n * 2);
        if (start + b * 256 < end) {
            const uint32_t pg = place(start + b * 256);
            noc_async_write(B + P_KEYOUT, page(carg(A_KEY), KEYPAGE, pg), KEYPAGE);
        }
    }
    if (me.q()) {
        pop(H_DONEQ);
        for (uint32_t i = 0; i < 32; ++i) noc_async_write(B + P_QN + i * T16, page(carg(A_QA), T16, me.q_row() * 32 + i), T16);
    }
    // the gates of this core's block of the matmul's output, in its order
    for (uint32_t r = 0, n = 0; r < me.rows(); ++r)
        for (uint32_t c = 0; c < PD_COLS; ++c) {
            const uint32_t t = W32(B + TILECOLS)[c];
            if (t >> 8 != 3) continue;
            cb_wait_front(H_GATE, 1);
            noc_async_write(B + P_GN + (n++ % GSLOTS) * T16, page(carg(A_GATE), T16, (me.x * PER + r) * 64 + (t & 255)), T16);
            noc_async_writes_flushed();
            cb_pop_front(H_GATE, 1);
        }
    noc_async_full_barrier();
    W32(B + STAMP_B)[0] = get_timestamp_32b();
}
