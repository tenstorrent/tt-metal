// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host: kernels/dfly_in.hpp (the root's part of the DFly2 IN forms 3 and 4, embed_hub.cpp HY4_IN_WALK == 3 / 4), the
// kernel's own header. Reads cases of whitespace-separated uint32 words and prints the outputs, one case a line:
//   "3 vocab mask ids[8] forced[9] hsrc[8] page[32]"  ->  "clear bcast[32] fed[16] src16[16]"
//   "4 vocab fed[16] drafts[8]"                       ->  "out[16]"
//   "5 vocab fed[16] drafts[8]"                       ->  "out[16]"   (prev5: a correction step's prev ids, WP7)
// (model/tests/test_dfly_in_host.py compares them with fused/model/walk.py dfly_in_walk / dfly_in_feed.)

#include <cstdint>
#include <cstdio>

#include "../kernels/dfly_in.hpp"

namespace {

bool read(uint32_t* v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) {
        unsigned w = 0;
        if (std::scanf("%u", &w) != 1) {
            return false;
        }
        v[i] = w;
    }
    return true;
}

void print(const uint32_t* v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) {
        std::printf(" %u", static_cast<unsigned>(v[i]));
    }
}

}  // namespace

int main() {
    unsigned form = 0;
    while (std::scanf("%u", &form) == 1) {
        if (form == 3) {
            uint32_t head[2], ids[8], forced[9], hsrc[8], page[32];
            if (!read(head, 2) || !read(ids, 8) || !read(forced, 9) || !read(hsrc, 8) || !read(page, 32)) {
                return 1;
            }
            uint32_t bcast[32], fed[16], src16[16];
            const uint32_t clear = hy4w::walk3(ids, forced, hsrc, page, head[0], head[1], bcast, fed, src16);
            std::printf("%u", static_cast<unsigned>(clear));
            print(bcast, 32);
            print(fed, 16);
            print(src16, 16);
            std::printf("\n");
        } else if (form == 4) {
            uint32_t vocab[1], fed[16], drafts[8], out[16];
            if (!read(vocab, 1) || !read(fed, 16) || !read(drafts, 8)) {
                return 1;
            }
            hy4w::feed4(fed, drafts, vocab[0], out);
            print(out, 16);
            std::printf("\n");
        } else if (form == 5) {
            uint32_t vocab[1], fed[16], drafts[8], out[16];
            if (!read(vocab, 1) || !read(fed, 16) || !read(drafts, 8)) {
                return 1;
            }
            hy4w::prev5(fed, drafts, vocab[0], out);
            print(out, 16);
            std::printf("\n");
        } else {
            return 1;
        }
    }
    return 0;
}
