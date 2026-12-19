// SPDX-License-Identifier: Apache-2.0
// Each worker owns one contiguous TP shard page (1024 columns) per row.
// Logits stay in L1 between the unperturbed and filtered Gumbel maxima.
#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"
#include "peak.hpp"
#include "penalty.hpp"

// The reducer overwrites tokens only after every scan participant reports
// the local maximum. Count the current input now, exactly once per step.
template <uint32_t begin, bool dump, typename Split, typename Logits>
void update_history(uint32_t base, uint32_t local, uint32_t rank, uint32_t worker, const Logits& logits) {
    using namespace sample;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr auto h_args = TensorAccessorArgs<begin>();
    constexpr auto c_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(h_args, get_arg_val<uint32_t>(7), columns * 4);
    const auto controls = TensorAccessor(c_args, get_arg_val<uint32_t>(8), rows * 16);
    const auto token = TensorAccessor(t_args, get_arg_val<uint32_t>(9), 128);
    const uint32_t params = local + batch * columns * 4 + Split::first * (rows * 16 + 128);
    auto policy_rows = reinterpret_cast<volatile tt_l1_ptr float*>(params);
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(params + rows * 16);
    noc_async_read(controls.get_noc_addr(0), params, rows * 16);
    noc_async_read(token.get_noc_addr(0), params + rows * 16, 128);
    noc_async_read_barrier();
    for (uint32_t r = Split::first; r < batch; r += Split::step) {
        if (policy_rows[4 * r + 2] != 0.f) {
            const uint32_t block = page_owner(worker, r);
            noc_async_read(history.get_noc_addr(r * workers + block), local + r * columns * 4, columns * 4);
        }
    }
    noc_async_read_barrier();
    for (uint32_t r = Split::first; r < batch; r += Split::step) {
        const auto p = policy_rows + 4 * r;
        const float repetition = p[2];
        if (repetition == 0.f) {
            continue;
        }
        const uint32_t address = local + r * columns * 4;
        auto counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + r * columns * 4);
        const uint32_t block = page_owner(worker, r);
        const uint32_t first = (rank * workers + block) * columns;
        const uint32_t index = ids[r] - first;
        if (index < columns) {
            counts[index] = counts[index] + 1;
            const uint32_t line_offset = (index & ~7U) * 4;
            noc_async_write(address + line_offset, history.get_noc_addr(r * workers + block) + line_offset, 32);
        }
        const float presence = p[0], frequency = p[1], inverse = p[3];
        for (uint32_t j = 0; j < columns; ++j) {
            const uint32_t h = counts[j];
            if (h) {
                row[j] = penalize(row[j], h, presence, frequency, repetition, inverse);
            }
        }
        if constexpr (dump) {
            const uint32_t offset = (r * workers + block) * columns;
            noc_async_write(
                base + r * columns * 4, logits.get_noc_addr(offset / page) + (offset % page) * 4, columns * 4);
        }
    }
    noc_async_write_barrier();
}

void kernel_main() {
    using namespace sample;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr bool fast = get_compile_time_arg_val(4);
    using Split = ScanRows<get_compile_time_arg_val(5)>;
    constexpr uint32_t region = get_compile_time_arg_val(6);
    constexpr uint32_t records = region == columns ? 0 : columns / region;
    constexpr uint32_t scratch = (batch * records * 4 + 127) & ~127U;
    constexpr auto args = TensorAccessorArgs<7>();
    const auto logits = TensorAccessor(args, get_arg_val<uint32_t>(0), page * 4);
    const uint32_t work = get_arg_val<uint32_t>(1);
    auto table = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_arg_val<uint32_t>(2));
    const uint32_t rank = get_arg_val<uint32_t>(3);
    const uint32_t block = get_arg_val<uint32_t>(4);
    const uint32_t x = get_arg_val<uint32_t>(5), y = get_arg_val<uint32_t>(6);
    const uint32_t page_base = (rank * workers + block) * columns;
    // A single page of shared scratch, never pushed. The two processors
    // read disjoint logit rows and use separate penalty metadata buffers.
    if constexpr (!Split::helper) {
        cb_reserve_back(0, 1);
    }
    const uint32_t base = get_write_ptr(0);
    const uint32_t out = base + batch * 4 * columns;
    auto result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    auto ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + line);
    for (uint32_t r = Split::first; r < batch; r += Split::step) {
        const uint32_t offset = (r * workers + page_owner(block, r)) * columns;
        noc_async_read(logits.get_noc_addr(offset / page) + (offset % page) * 4, base + r * 4 * columns, 4 * columns);
    }
    noc_async_read_barrier();
    if constexpr (get_compile_time_arg_val(2)) {
        update_history<args.next_compile_time_args_offset(), get_compile_time_arg_val(3) != 0, Split>(
            base, out + line + control_size + scratch, rank, block, logits);
    }
    // Semaphores 0 and 1 are otherwise used only on the reducer core.
    // The helper cannot signal completion of round two until the primary
    // has collected round one and fetched the temperature and cutoff data.
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    constexpr uint32_t helper_done = lists_sem, policy_ready = payload_sem;
    for (uint32_t round = 0; round < 2; ++round) {
        if (round) {
            if constexpr (Split::helper) {
                noc_semaphore_wait(sem(policy_ready), 1);
            } else {
                noc_semaphore_wait(sem(control_sem), 1);
                noc_async_read(get_noc_addr(x, y, work + control), out + line, control_size);
                noc_async_read_barrier();
                if constexpr (Split::dual) {
                    noc_semaphore_set(sem(policy_ready), 1);
                }
            }
        }
        for (uint32_t r = Split::first; r < batch; r += Split::step) {
            const uint32_t first = page_owner(page_base / columns, r) * columns;
            const auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + r * columns * 4);
            auto bounds = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + line + control_size) + r * records;
            Peak choice{0, 0xffffffffU};
            if (!round) {
                if constexpr (fast) {
#ifdef NEMO_SAMPLE_SCORE_FIRST
                    choice = score_first_peak<columns, region>(row, first, bounds);
#else
                    choice = region_peak<columns, region>(row, first, bounds);
#endif
                } else {
                    for (uint32_t j = 0; j < columns; ++j) {
                        const uint32_t score = key(row[j]);
                        if (score > choice.score) {
                            choice = {score, first + j};
                        }
                    }
                }
            } else {
                const auto c = ctl + r * 5;
                const uint32_t threshold = c[0], pos = c[1], lo = c[2], hi = c[3], t = c[4];
                if (!t || (pos >> 31)) {
                    continue;  // retain the unperturbed local maximum
                }
                const float temperature = __builtin_bit_cast(float, t);
                if (!fast || result[2 * r] >= threshold) {
                    choice = fast && threshold > 0x80000000U
                                 ? region_filtered<true, columns, region>(
                                       row, first, threshold, pos, lo, hi, temperature, table, bounds)
                                 : region_filtered<false, columns, region>(
                                       row, first, threshold, pos, lo, hi, temperature, table, bounds);
                }
            }
            result[2 * r] = choice.score;
            result[2 * r + 1] = choice.id;
        }
        if constexpr (Split::helper) {
            noc_semaphore_set(sem(helper_done), round + 1);
        } else {
            if constexpr (Split::dual) {
                noc_semaphore_wait(sem(helper_done), round + 1);
            }
            noc_async_write(out, get_noc_addr(x, y, work + block * line), line);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(lists_sem)), 1);
            noc_async_atomic_barrier();
        }
    }
}
