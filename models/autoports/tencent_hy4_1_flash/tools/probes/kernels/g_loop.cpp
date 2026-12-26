// SPDX-License-Identifier: Apache-2.0
// Engram token loop without a model: publish a token line, wait for the four layers' rows, repeat every `gap` cycles.
#include "engram_loop.hpp"

void kernel_main() {
    uint32_t a = 0;
    auto arg = [&]() { return get_arg_val<uint32_t>(a++); };
    const uint32_t steps = arg(), gap = arg(), publisher = arg(), region = arg(), region_bytes = arg(), layer_bytes = arg(),
                   slots = arg(), bytes = arg(), users = arg(), lo = arg(), hi = arg(), res = arg(), list = arg(),
                   pull = arg(), seq0 = arg(), check = arg(), line = arg(), chip = arg(), chips = arg();
    volatile tt_l1_ptr uint32_t* R = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res);
    // result words: 0 state, 1 rows that changed after their flag, 2 slow steps, 3 last feed | 16 histogram to layer 1's
    // rows | 2064 to the last layer's (128-cycle bins) | 4112 slow steps (step, cycles) | 4624 checksums
    uint32_t rnd = 0x9E3779B9u ^ seq0, late = 0, slow = 0, seq = seq0;
    volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line + 64);
    auto rows = [&](uint32_t l) { return engram::rows_addr(region + l * region_bytes, seq, slots, layer_bytes); };
    auto take = [&](uint32_t l) {
        if (!engram::wait_rows(region + l * region_bytes, seq)) {
            return false;
        }
        if (pull) {
            engram::pull_rows(rows(l), bytes, 4096 + ((seq % slots) * 4 + l) * layer_bytes, lo, hi);
            noc_async_read_barrier();
        }
        return true;
    };
    auto sum = [&](uint32_t step) {  // from the end: what the host wrote last is read first
        uint32_t s = 0;
        invalidate_l1_cache();
        for (uint32_t l = 0; l < 4; l++) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows(3 - l));
            for (uint32_t i = bytes / 4; i-- > 0;) {
                s = ((s << 5) | (s >> 27)) ^ p[i];
            }
        }
        R[4624 + step] = s;
        // One slot is only safe when no chip still reads the rows of the step whose token goes out. A model has that by
        // its all-reduces; here every chip reports to a line in the host's page and the publisher reads those lines.
        volatile tt_l1_ptr uint32_t* ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line + 128);
        ack[0] = seq;
        noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
            noc_index, line + 128, NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), (((uint64_t)hi << 32) | lo) + 1024 + 64 * chip, 64, 1);
        noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
        noc_async_write_barrier();
        for (uint32_t done = 0; publisher && done < chips;) {
            engram::pull_rows(line + 192, 64 * chips, 1024, lo, hi);
            noc_async_read_barrier();
            invalidate_l1_cache();
            done = 0;
            for (uint32_t c = 0; c < chips; c++) {
                done += reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line + 192)[16 * c] == seq;
            }
        }
    };
    bool ok = true;
    for (uint32_t l = 0; l < 4 && ok; l++) {  // the first feed is a reload
        ok = take(l);
    }
    if (ok && check) {
        sum(0);
    }
    for (uint32_t i = 0; i < steps && ok; i++) {
        const uint64_t start = get_timestamp();
        while (get_timestamp() - start < gap);
        seq++;
        for (uint32_t b = 0; b < users; b++) {
            rnd ^= rnd << 13, rnd ^= rnd >> 17, rnd ^= rnd << 5;
            tok[b] = list ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list)[i * 16 + b] : (rnd >> 8) % 120000;
        }
        const uint32_t t0 = (uint32_t)get_timestamp();
        if (publisher) {
            engram::publish(line, tok, users, seq, lo, hi);
        }
        ok = take(0);
        const uint32_t t1 = (uint32_t)get_timestamp();
        for (uint32_t l = 1; l < 4 && ok; l++) {
            ok = take(l);
        }
        const uint32_t t2 = (uint32_t)get_timestamp();
        if (!ok) {
            break;
        }
        if (publisher) {
            const uint32_t x = (t1 - t0) >> 7, y = (t2 - t0) >> 7;
            R[16 + (x > 2047 ? 2047 : x)]++;
            R[2064 + (y > 2047 ? 2047 : y)]++;
            if (t1 - t0 > 40 * 1350 && slow < 256) {
                R[4112 + 2 * slow] = i, R[4113 + 2 * slow] = t1 - t0;
                slow++;
            }
        }
        if (check) {
            sum(i + 1);
        } else {  // 64 probes at the end of each layer's rows and 64 spread over them: read now, and again later
            uint32_t s[2] = {0, 0};
            for (uint32_t pass = 0; pass < 2; pass++) {
                invalidate_l1_cache();
                for (uint32_t l = 0; l < 4; l++) {
                    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows(l));
                    const uint32_t n = bytes / 4, d = n / 64;
                    for (uint32_t j = 1; j <= 16; j++) {
                        s[pass] = (s[pass] * 33) ^ p[n - j];
                    }
                    for (uint32_t j = 1; j <= 16; j++) {
                        s[pass] = (s[pass] * 33) ^ p[n - 4 * j * d + 3];
                    }
                }
                const uint64_t w = get_timestamp();
                while (pass == 0 && get_timestamp() - w < 8 * 1350);
            }
            late += s[0] != s[1];
        }
    }
    noc_async_write_barrier();
    R[1] = late, R[2] = slow, R[3] = seq;
    R[0] = ok ? 1 : 2;
}
