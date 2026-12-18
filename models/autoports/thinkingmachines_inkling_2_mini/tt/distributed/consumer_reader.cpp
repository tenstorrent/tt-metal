// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../controller/dm.hpp"
#include "consumer.hpp"

void kernel_main() {
    using namespace ink;
    const distributed::Consumer p;
    const auto weights = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(7));
    for (unsigned k = 0; k < 2; ++k) {
        stream<1, 72, 24>(weights, (p.column + (k < p.valid ? k : 0)) * 72);
    }
    const Noc noc;
    const control::Group producers{8}, peers{32};
    DataflowBuffer raw(0);
    const auto base = DataflowBuffer(20).get_write_ptr();
    auto ready = [&](unsigned n) {
        // An independent semaphore for each of the (at most nine)
        // producer events. Fanout on 4 is monotonic. The next leader
        // must itself observe all previous releases before broadcasting.
        if (p.index == n / 4) {
            Semaphore<>(n % 4).wait(24);
            peers.notify(p.cols, 4);
        }
        Semaphore<>(4).wait_min(n + 1);
    };
    auto read = [&](unsigned row) {
        raw.reserve_back(144);
        for (unsigned j = 0; j < 24; ++j) {
            const unsigned id = (j + p.index) % 24;
            const auto xy = producers.coord(id);
            noc.async_read(
                UnicastEndpoint{},
                raw,
                12288,
                {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = base + row * 12288},
                {.offset_bytes = id * 12288});
        }
        noc.async_read_barrier();
        raw.push_back(144);
    };
    distributed::tasks(p, read, ready);
}
