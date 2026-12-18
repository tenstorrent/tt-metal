// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// CPU schedule check. Compile in the model directory with
// c++ -std=c++17 tests/row_team_test.cpp -o /tmp/ink_row_team
#include <array>
#include <cassert>
#include <cstdint>

static std::array<unsigned, 9> args;
template <typename T>
T get_arg_val(unsigned n) {
    return args.at(n);
}
#define INK_ROW_PRODUCER
#include "../tt/distributed/shape.hpp"
#include "../tt/distributed/consumer.hpp"

int main() {
    using namespace ink::distributed;
    for (unsigned slots = 1; slots <= 8; ++slots) {
        for (unsigned rank = 0; rank < 4; ++rank) {
            for (unsigned group = 0; group < 3; ++group) {
                args = {0, group, 4 * slots, 4, 1, 0, 3, rank, 1024};
                const Job p;
                assert(p.slots() == slots && p.first() == rank * slots);
                for (unsigned s = 0; s < slots; ++s) {
                    auto i = p.first() + s;
                    assert(p.own(i) && p.branch(i) == group && p.row(i) == 1024 + 32 * i);
                }
                assert(!p.own(p.first() + slots));
            }
            args = {0, 26, slots, rank, 32, 0, 2, 0, 0};
            const Consumer c;
            std::array<bool, 32> seen{};
            unsigned done = 0;
            tasks(
                c,
                [&](unsigned row) {
                    assert(row < 4 * slots && !seen.at(row));
                    seen[row] = true;
                    auto slot = row % slots;
                    if (row / slots == rank) {
                        assert(slot + 1 == done);
                    } else if (done <= slots) {
                        // Ordered stream D0,D1,F0,D2,F1,...,Dk,F{k-1},Fk.
                        // F[j] completes at packet 6*(j+1)+3 before drain.
                        assert(done >= 3 && 6 * (done - 2) + 3 >= 6 * (slot + 1) + 3);
                    }
                },
                [&](unsigned n) {
                    assert(n == done && n / 4 < 3);
                    ++done;
                });
            assert(done == slots + 1);
            for (unsigned j = 0; j < 4 * slots; ++j) {
                assert(seen[j]);
            }
        }
    }
}
