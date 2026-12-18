// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// CPU-only property checks for the device's page and reducer assignments.
#ifdef NDEBUG
#error "These schedule checks require assertions"
#endif
#define INK_RESIDENT_ATTN 1
#define INKLING_FIXED_SPLITS 1
#define INKLING_TEAM_REDUCE 1
#define INKLING_PROLOGUE_GROUPS 1
#include "sdpa.hpp"
#include "burst.hpp"
#include "wide.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>

namespace {
using namespace ink::attn;
constexpr unsigned limit = 1u << 20;

// Align a scaled normal FP16 probability with a BF16 rounding
// operation. Check the integer mapping for each FP32 bit pattern
// between the subnormal cutoff and a unit probability, inclusive.
void probability_encoding() {
    constexpr unsigned bias = (127 - 15 - 14) << 23;
    for (unsigned bits = (127 - 28) << 23; bits <= 127u << 23; ++bits) {
        unsigned expected = (bits + (4095u - bias) + ((bits >> 13) & 1)) >> 13;
        unsigned aligned = (bits - bias) << 3;
        unsigned rne = (aligned + 32767u + ((aligned >> 16) & 1)) >> 16;
        assert(expected == rne);
        assert((aligned & 0x7f800000u) != 0 && (aligned & 0x7f800000u) != 0x7f800000u);
    }
}
void burst_layout() {
    unsigned key[16], value[16];
    for (unsigned j = 0; j < 8; ++j) {
        for (unsigned high = 0; high < 2; ++high) {
            key[burst::key_pair(j) + high] = j + 8 * high;
            value[2 * j + high] = j + 8 * high;
        }
    }
    for (unsigned k = 0; k < 4; ++k) {
        for (unsigned n = 0; n < 4; ++n) {
            assert(key[4 * k + burst::score(n)] == n * 4 + k);
            assert(value[burst::value_row(k) + 2 * n] == 4 * k + n);
        }
    }
}
void prologue_owners() {
    for (unsigned batch = 1; batch <= max_users; ++batch) {
        for (bool contiguous : {false, true}) {
            unsigned owners[max_users][22]{};
            for (unsigned worker = 0; worker < ProloguePlan::count; ++worker) {
                ProloguePlan plan(worker, batch, contiguous);
                assert(plan.role < 22 && plan.last <= batch);
                for (unsigned row = plan.first; row < plan.last; ++row) {
                    ++owners[row][plan.role];
                    if (plan.role >= 16) {
                        assert(ProloguePlan::gate(plan.role - 16, row, contiguous) == worker);
                    }
                    if (contiguous) {
                        assert(plan.role == worker);
                    }
                }
            }
            for (unsigned row = 0; row < batch; ++row) {
                for (unsigned n : owners[row]) {
                    assert(n == 1);
                }
            }
        }
    }
}

void reducers() {
    for (unsigned batch = 1; batch <= max_users; ++batch) {
        unsigned writes[max_users][6]{};
        for (unsigned worker = 0; worker < workers; ++worker) {
            Reduction task(worker, batch);
            if (!task.stop) {
                continue;
            }
            assert(task.stop <= batch && task.head < 6 && task.first % 2 == 0);
            if (worker < 64) {
                assert(task.stop == task.first + 2 && task.stop < batch && worker / 32 == task.head / 3);
            } else {
                assert(task.stop == batch && task.head == worker - 64);
            }
            for (unsigned user = task.first; user < task.stop; ++user) {
                ++writes[user][task.head];
            }
        }
        for (unsigned user = 0; user < batch; ++user) {
            for (auto count : writes[user]) {
                assert(count == 1);
            }
        }
    }
}

void stripes() {
    // The five possible physical fan-outs cover every batch. Each local
    // accumulator handles the same logical stripe on every subsequent pass.
    for (unsigned batch = 1; batch <= max_users; batch *= 2) {
        unsigned n = physical_splits(batch);
        assert(n * batch == 32);
        for (bool full : {false, true}) {
            for (unsigned index = 0; index <= limit; ++index) {
                unsigned pos = index == limit ? UINT32_MAX : index;
                unsigned first = (!full && pos >= 1024 ? pos - 1023 : 0) / page_tokens;
                unsigned count = pos == UINT32_MAX ? 0 : pos / page_tokens + 1 - first;
                unsigned splits = std::min(count, 32u);
                assert(active_splits(pos, full) == splits);
                for (unsigned worker = 0; worker < n; ++worker) {
                    Schedule plan(pos, worker, batch, full);
                    assert(plan.count == (count + n - 1 - worker) / n);
                    if (!plan.count) {
                        continue;
                    }
                    assert(plan.page(0) == pos / page_tokens - worker);
                    assert(plan.page(plan.count - 1) >= first && plan.page(plan.count - 1) < first + n);
                    assert(plan.step == n);
                    if (plan.count > 32 / n) {
                        assert(plan.page(0) - plan.page(32 / n) == 32);
                    }
                    unsigned last = (std::min(plan.count, 32 / n) - 1) * n + worker;
                    assert(last < splits && last + n >= splits);
                }
            }
        }
    }
}

void chunks(unsigned start, unsigned length, bool full) {
    wide::Parameters p{0, start, length, full};
    unsigned seen[4096]{};
    assert(length <= 4096 && length + start <= limit);
    for (unsigned task = 0; task < p.q_count(); task += 6) {
        wide::QueryTask block(p, task);
        for (unsigned row = 0; row < block.rows; ++row) {
            unsigned i = block.offset + row;
            assert(i < length);
            ++seen[i];
            unsigned pos = start + i;
            unsigned first = (!full && pos >= 1024 ? pos - 1023 : 0) / page_tokens;
            assert(block.first <= first && block.last >= pos / page_tokens);
            unsigned rotation = wide::stripe_shift(p, block, row);
            assert(rotation <= 1);
            if (rotation) {
                assert(full && pos / page_tokens >= 32 && block.last == 1 + pos / page_tokens);
            }
            if (full && (start + block.offset) / page_tokens >= 32) {
                // Each eligible page has a previous value in the same slot
                // 32 steps earlier. One or two query pages can participate.
                unsigned oldest_dense = (start + block.offset) / page_tokens - 32;
                assert(oldest_dense + 32 <= pos / page_tokens);
                assert(pos / page_tokens + rotation == block.last);
                for (unsigned s = 0; s < 32; ++s) {
                    unsigned previous = pos / page_tokens - s;
                    assert((s + rotation) % 32 == (block.last - previous) % 32);
                }
            }
            for (unsigned page = block.first; page <= block.last; ++page) {
                bool selected = pos >= page * page_tokens && (full || pos - page * page_tokens < 1151);
                assert(selected == (page >= first && page <= pos / page_tokens));
            }
        }
    }
    for (unsigned i = 0; i < length; ++i) {
        assert(seen[i] == 1);
    }
}
}  // namespace
int main() {
    probability_encoding();
    burst_layout();
    prologue_owners();
    reducers();
    stripes();
    for (unsigned base : {0u, 128u, 1024u, 3968u, 4096u, 32768u, limit - 8192}) {
        for (unsigned start = base; start < base + 128; ++start) {
            for (unsigned length : {1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 129, 256, 512, 2048, 4096}) {
                chunks(start, length, false);
                chunks(start, length, true);
            }
        }
    }
    std::puts("Passed reducer coverage, all decode positions and unaligned prefill schedules");
}
