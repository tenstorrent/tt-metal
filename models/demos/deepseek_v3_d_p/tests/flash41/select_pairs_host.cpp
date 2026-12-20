// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "../../tt/deepseek_v41/select_pairs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
    std::mt19937 random(41);
    std::array<uint32_t, 256> counts{};
    std::array<uint32_t, 512> got{};
    constexpr uint32_t base = 10496;
    for (uint32_t n : {0u, 1u, 511u, 512u, 513u, 768u, 2560u, 30720u}) {
        std::vector<uint16_t> scores(n);
        for (int trial = 0; trial < 32; ++trial) {
            for (auto& value : scores) {
                value = trial == 0 ? 0x3f80 : trial == 1 ? random() & 0x8000 : random() & 0xffff;
                if ((value & 0x7f80) == 0x7f80) {
                    value = 0;
                }
            }
            flash_history::select_pairs(scores.data(), got.data(), counts.data(), n, base);
            std::vector<uint32_t> expected(n);
            std::iota(expected.begin(), expected.end(), base);
            auto as_float = [&](uint32_t i) {
                return std::bit_cast<float>(static_cast<uint32_t>(scores[i - base]) << 16);
            };
            std::stable_sort(
                expected.begin(), expected.end(), [&](uint32_t i, uint32_t j) { return as_float(i) > as_float(j); });
            expected.resize(512, 0xffffffffu);
            std::sort(expected.begin(), expected.end());
            if (!std::equal(expected.begin(), expected.end(), got.begin())) {
                std::cerr << "Mismatch at " << n << " rows, trial " << trial << "\n";
                return 1;
            }
        }
    }
    std::cout << "256 prefix and tie cases passed\n";
}
