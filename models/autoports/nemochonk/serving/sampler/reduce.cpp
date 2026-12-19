// SPDX-License-Identifier: Apache-2.0
// Local and ring merges. Each record is (ordered float key, global id).
#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"
#include "math.hpp"

void kernel_main() {
    using namespace sample;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr auto t_args = TensorAccessorArgs<1>();
    constexpr auto p_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    const auto token = TensorAccessor(t_args, get_arg_val<uint32_t>(0), 128);
    const auto pos = TensorAccessor(p_args, get_arg_val<uint32_t>(1), 128);
    const auto params = TensorAccessor(m_args, get_arg_val<uint32_t>(2), rows * 16);
    const uint32_t work = get_arg_val<uint32_t>(3);
    auto at = [=](uint32_t offset) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work + offset); };
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    noc_async_read(token.get_noc_addr(0), work + tokens, 128);
    noc_async_read(pos.get_noc_addr(0), work + positions, 128);
    noc_async_read(params.get_noc_addr(0), work + policy, rows * 16);
    noc_async_read_barrier();
    for (uint32_t round = 0; round < 2; ++round) {
        noc_semaphore_wait(sem(lists_sem), workers);
        noc_semaphore_set(sem(lists_sem), 0);
        auto local = at(payload + round * line);
        for (uint32_t r = 0; r < batch; ++r) {
            uint32_t best = 0, winner = 0xffffffffU;
            // Visit logical blocks in token order for first-ID tie breaking.
#ifdef NEMO_SAMPLE_ROTATE
            for (uint32_t group = 0; group < workers; group += 8) {
                const uint32_t base = page_owner(group, r) * line + 8 * r;
                for (uint32_t j = 0; j < 8; j += 4) {
                    const auto list = at(base + j * line);
                    const uint32_t a = list[0], b = list[line / 4], c = list[line / 2], d = list[3 * line / 4];
                    auto consider = [&](uint32_t score, uint32_t lane) {
                        if (__builtin_expect(score > best, false)) {
                            best = score;
                            winner = list[lane * line / 4 + 1];
                        }
                    };
                    consider(a, 0);
                    consider(b, 1);
                    consider(c, 2);
                    consider(d, 3);
                }
            }
#else
            for (uint32_t w = 0; w < workers; ++w) {
                const auto item = at(w * line + 8 * r);
                const uint32_t score = item[0];
                if (score > best) {
                    best = score;
                    winner = item[1];
                }
            }
#endif
            local[2 * r] = best;
            local[2 * r + 1] = winner;
        }
        noc_semaphore_inc(get_noc_addr(get_semaphore(payload_sem)), 1);
        noc_async_atomic_barrier();
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(4 + round));
        noc_semaphore_wait(ready, tp);
        noc_semaphore_set(ready, 0);
        for (uint32_t r = 0; r < batch; ++r) {
            uint32_t best = 0, winner = 0xffffffffU;
            for (uint32_t d = 0; d < tp; ++d) {
                const auto item = at(slots + (round * tp + d) * line + 8 * r);
                const uint32_t score = item[0];
                if (score > best) {
                    best = score;
                    winner = item[1];
                }
            }
            const uint32_t position = at(positions)[r];
            if (!round) {
                auto c = at(control) + 5 * r;
                const auto p = at(policy) + 4 * r;
                const uint32_t delta = p[3];
                const float cutoff = unkey(best) + __builtin_bit_cast(float, delta);
                c[0] = key(__builtin_bit_cast(uint32_t, cutoff));
                c[1] = position;
                c[2] = p[0];
                c[3] = p[1];
                c[4] = p[2];
            } else if (!(position >> 31)) {
                at(tokens)[r] = winner;
                at(positions)[r] = position + 1;
            }
        }
        if (!round) {
            for (uint32_t w = 0; w < workers; ++w) {
                const auto xy = get_arg_val<uint32_t>(6 + w);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(control_sem)), 1);
            }
            noc_async_atomic_barrier();
        }
    }
#ifdef NEMO_DECODE_CLOCK
    static_assert(batch <= 16);
    const uint32_t end = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    at(tokens)[28] = end;
    at(tokens)[29] = ~end;
#endif
    noc_async_write(work + tokens, token.get_noc_addr(0), 128);
    noc_async_write(work + positions, pos.get_noc_addr(0), 128);
    noc_async_write_barrier();
}
