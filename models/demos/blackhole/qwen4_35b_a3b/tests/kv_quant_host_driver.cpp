// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// clang-format off
// Host driver of ttnn/fused/qsa_q4/kernels/kv_quant.h (compiled by tests/test_kv_quant_header_no_device.py with g++ and
// run against the python table / ``kv_quant_ref.quant_row``).  The header is the code the device kernel runs: this
// binary runs the SAME source on the host, byte for byte.
//   kv_quant_host_driver sweep  -> stdout: for each element position p in 0..3 and each bf16 pattern b in 0..65535
//                                  (the other three elements are LCG-random patterns): the two input words x0, x1
//                                  (4 B each, little endian), the output word (4 B) and the NaN-count delta (4 B)
//   kv_quant_host_driver row KS LANE -> stdin: 16 pack tiles (16 * 2048 B, the lane row of every tile at its face
//                                  position); stdout: 64 B canary + row bytes + 64 B canary (the row buffer is
//                                  pre-filled with 0xA5) + NaN count (4 B)
//   kv_quant_host_driver rowsrm KS N -> the PREFILL assembly (write_row_rm): stdin: N source rows (N * 1024 B, each 512 bf16 = [V 256 | K 256], row-major); stdout: for every row its
//                                  row bytes (the row buffer is pre-filled with 0xA5 between two 64 B canaries; rc 4 if a canary changed) + the NaN count (4 B)
//   kv_quant_host_driver bytes  -> stdout: row_bytes<false>(), row_bytes<true>() (4 B each)
// clang-format on
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kv_quant.h"

static uint32_t lcg_state = 12345;
static uint32_t lcg() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state >> 8;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        return 2;
    }
    if (!strcmp(argv[1], "sweep")) {
        for (uint32_t pos = 0; pos < 4; ++pos) {
            for (uint32_t b = 0; b < 65536; ++b) {
                uint32_t e[4] = {lcg() & 0xFFFF, lcg() & 0xFFFF, lcg() & 0xFFFF, lcg() & 0xFFFF};
                e[pos] = b;
                const uint32_t x[2] = {e[0] | (e[1] << 16), e[2] | (e[3] << 16)};
                uint32_t nan = 0;
                const uint32_t out = kv_quant::word4(x[0], x[1], nan);
                const uint32_t rec[4] = {x[0], x[1], out, nan};
                fwrite(rec, 4, 4, stdout);
            }
        }
        return 0;
    }
    if (!strcmp(argv[1], "bytes")) {
        const uint32_t v[2] = {kv_quant::row_bytes<false>(), kv_quant::row_bytes<true>()};
        fwrite(v, 4, 2, stdout);
        return 0;
    }
    if (!strcmp(argv[1], "rowsrm") && argc == 4) {
        const bool ks = atoi(argv[2]) != 0;
        const size_t n = static_cast<size_t>(atoi(argv[3]));
        const uint32_t rb = ks ? kv_quant::row_bytes<true>() : kv_quant::row_bytes<false>();
        std::vector<uint32_t> src(n * 256);
        if (fread(src.data(), 4, src.size(), stdin) != src.size()) {
            return 3;
        }
        std::vector<uint32_t> buf(16 + 144 + 16);  // 64 B canary | up to 576 B row | 64 B canary
        for (size_t r = 0; r < n; ++r) {
            std::fill(buf.begin(), buf.end(), 0xA5A5A5A5u);
            uint32_t nan = 0;
            uint32_t* row = buf.data() + 16;
            if (ks) {
                kv_quant::write_row_rm<true>(src.data() + r * 256, row, nan);
            } else {
                kv_quant::write_row_rm<false>(src.data() + r * 256, row, nan);
            }
            for (uint32_t i = 0; i < 16; ++i) {
                if (buf[i] != 0xA5A5A5A5u || buf[16 + rb / 4 + i] != 0xA5A5A5A5u) {
                    return 4;  // a write before the row or past its last byte
                }
            }
            fwrite(row, 1, rb, stdout);
            fwrite(&nan, 4, 1, stdout);
        }
        return 0;
    }
    if (!strcmp(argv[1], "row") && argc == 4) {
        const bool ks = atoi(argv[2]) != 0;
        const uint32_t lane = static_cast<uint32_t>(atoi(argv[3]));
        std::vector<uint32_t> pack(16 * 2048 / 4);
        if (fread(pack.data(), 4, pack.size(), stdin) != pack.size()) {
            return 3;
        }
        const uint32_t rb = ks ? kv_quant::row_bytes<true>() : kv_quant::row_bytes<false>();
        std::vector<uint32_t> buf(16 + 144 + 16, 0xA5A5A5A5u);  // 64 B canary | up to 576 B row | 64 B canary
        uint32_t nan = 0;
        const uint32_t* src = pack.data();
        uint32_t* row = buf.data() + 16;
        if (ks) {
            kv_quant::write_row<true>(lane, src, row, nan);
        } else {
            kv_quant::write_row<false>(lane, src, row, nan);
        }
        // canaries: the 16 words before the row, the 16 words after ``rb`` bytes
        std::vector<uint32_t> after(buf.begin() + 16 + rb / 4, buf.begin() + 16 + rb / 4 + 16);
        fwrite(buf.data(), 4, 16, stdout);
        fwrite(row, 1, rb, stdout);
        fwrite(after.data(), 4, 16, stdout);
        fwrite(&nan, 4, 1, stdout);
        return 0;
    }
    return 2;
}
