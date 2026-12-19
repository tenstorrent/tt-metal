// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"

namespace pf::resident {
template <uint32_t Buffer, uint32_t Count, typename Input>
inline void load(const Input& x, uint32_t first, uint32_t lane) {
    cb_reserve_back(Buffer, Count);
    const auto dst = get_write_ptr(Buffer);
    static_assert(Count % 4 == 0);
    for (uint32_t i = 0; i < 2 * Count; i += 8) {
        for (uint32_t j = 0; j < 8; ++j) {
            const auto page = i + ((j + lane) & 7);
            noc_async_read(x.get_noc_addr(first + page), dst + page * X_PAGE, X_PAGE);
        }
    }
    noc_async_read_barrier();
    cb_push_back(Buffer, Count);
}
}  // namespace pf::resident

void kernel_main() {
    using namespace pf;
    using namespace pf::resident;
    const auto lane = get_arg_val<uint32_t>(0);
    const auto input = TensorAccessor(xa, get_arg_val<uint32_t>(2), X_PAGE);
    load<IQ, LANES * 4>(input, IQ_FIRST, lane);
#ifdef NEMO_PROBE_META
    load<WEIGHTS, LANES>(input, PACKED_FIRST, lane);
#else
    load<WEIGHTS, LANES>(input, INVERT ? PACKED_FIRST : WEIGHT_FIRST, lane);
#endif
    if constexpr (!INVERT) {
        load<BOUNDS, LANES>(input, MASK_FIRST, lane);
    }
    if constexpr (!RAW) {
        load<IK, LANES * 4>(input, IK_FIRST, lane);
    }
    if constexpr (ROUTE) {
        const auto out = TensorAccessor(ya, get_arg_val<uint32_t>(3), PACKET);
        const auto begin = get_arg_val<uint32_t>(1) * (LANES + SAMPLE_PAGES);
        vote(REGISTER_SLOT);
        auto stage = [&](uint32_t index) { load<IK_RM, 4>(input, RAW_FIRST + key(lane, index) * 8, lane); };
        if constexpr (RAW) {
            stage(0);
            stage(1);
        }
        for (uint32_t round = 0; round < ROUNDS; ++round) {
            noc_semaphore_wait(ptr(get_semaphore(READY_SLOT + round % SLOTS)), signal(round));
            invalidate_l1_cache();
            const auto base = get_read_ptr(INBOX) + box(round);
            for (uint32_t j = 0; j < LANES; ++j) {
                const auto page = base + j * PACKET;
                sample(round, j, page);
                if (round + 1 == ROUNDS) {
                    noc_async_write(page, out.get_noc_addr(begin + j), PACKET);
                }
            }
            if (round + 1 == ROUNDS) {
                noc_async_write_barrier();
            }
            vote(FREE_SLOT + round % SLOTS);
            if constexpr (RAW) {
                if (round + 2 < ROUNDS) {
                    stage(round + 2);
                }
            }
        }
        flush(begin, out);
    }
}
