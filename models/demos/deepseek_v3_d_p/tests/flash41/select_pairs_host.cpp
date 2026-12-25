// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/deepseek_prefill/flash_cache/device/kernels/dataflow/compose_indices.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
    std::mt19937 random(41);
    std::array<uint32_t, 256> counts{};
    std::array<uint32_t, 512> got{};
    std::array<uint32_t, 1024> ranked{}, scratch{};
    constexpr uint32_t base = 10496;
    for (uint32_t n : {0u, 1u, 511u, 512u, 513u, 768u, 2560u, 30720u, 65537u, 522240u, 524800u}) {
        std::vector<uint16_t> scores(n);
        for (int trial = 0; trial < 32; ++trial) {
            const auto blocks_kept = trial % 4 < 2 ? 512u : 2048u;
            for (auto& value : scores) {
                value = trial < 4 ? 0x3f80 : trial < 8 ? random() & 0x807f : random() & 0xffff;
                if ((value & 0x7f80) == 0x7f80) {
                    value = 0;
                }
            }

            std::vector<uint32_t> expected(n);
            std::iota(expected.begin(), expected.end(), base);
            auto as_float = [&](uint32_t i) {
                if ((scores[i - base] & 0x7f80) == 0) {
                    return 0.0f;
                }
                return std::bit_cast<float>(static_cast<uint32_t>(scores[i - base]) << 16);
            };
            std::stable_sort(
                expected.begin(), expected.end(), [&](uint32_t i, uint32_t j) { return as_float(i) > as_float(j); });
            // Give shared top-k the opposite tie order to the desired result.
            std::vector<uint32_t> order(n);
            std::iota(order.begin(), order.end(), 0u);
            auto by_rank = [&](uint32_t i, uint32_t j) {
                const auto x = as_float(i + base), y = as_float(j + base);
                return x != y ? x > y : i > j;
            };
            // Model the two-level reduction for long rows. Keep only the selected
            // blocks with the largest live maxima, preferring late blocks on
            // ties. The final partial block may have as few as one key.
            if (n > blocks_kept * 32) {
                std::vector<uint32_t> blocks;
                for (uint32_t i = 0; i < n; i += 32) {
                    const auto end = order.begin() + std::min(n, i + 32);
                    blocks.push_back(*std::min_element(order.begin() + i, end, by_rank));
                }
                std::partial_sort(blocks.begin(), blocks.begin() + blocks_kept, blocks.end(), by_rank);
                order.clear();
                for (size_t j = 0; j < blocks_kept; ++j) {
                    const uint32_t start = blocks[j] / 32 * 32;
                    for (uint32_t i = start; i < std::min(n, start + 32); ++i) {
                        order.push_back(i);
                    }
                }
            }
            const auto size = std::min(order.size(), blocks_kept == 512 ? size_t{512} : ranked.size());
            std::partial_sort(order.begin(), order.begin() + size, order.end(), by_rank);
            std::copy_n(order.begin(), size, ranked.begin());
            auto score = [&](uint32_t i) { return as_float(i + base); };
            std::array<uint32_t, 512> striped{};
            constexpr uint32_t stride = 16416;
            auto compose = [&]<uint32_t ranks>() {
                flash_history::compose_pairs<0, ranks>(
                    ranked.data(), got.data(), scratch.data(), counts.data(), n, base, score);
                std::copy_n(order.begin(), size, ranked.begin());
                flash_history::compose_pairs<stride, ranks>(
                    ranked.data(), striped.data(), scratch.data(), counts.data(), n, base, score);
            };
            if (blocks_kept == 512) {
                compose.template operator()<512>();
            } else {
                compose.template operator()<1024>();
            }
            for (uint32_t i = 0; i < striped.size(); ++i) {
                const uint32_t pair = got[i] - base;
                const uint32_t address = base + pair / 32 % 32 * stride + pair / 1024 * 32 + pair % 32;
                if (striped[i] != (got[i] == 0xffffffffu ? got[i] : address)) {
                    std::cerr << "Striped mismatch at " << n << " rows, trial " << trial << "\n";
                    return 1;
                }
            }
            expected.resize(512, 0xffffffffu);
            std::sort(expected.begin(), expected.end());
            if (!std::equal(expected.begin(), expected.end(), got.begin())) {
                std::cerr << "Mismatch at " << n << " rows, trial " << trial << "\n";
                return 1;
            }
        }
    }
    // Every ranked key ties, and the native sorter chose the last 512 in reverse order.
    // Include an out-of-range key to verify the sentinel stays masked through address translation.
    for (uint32_t i = 0; i < 512; ++i) {
        ranked[i] = 1024 - i;
    }
    auto no_scores = [](uint32_t) -> uint32_t { std::abort(); };
    flash_history::compose_pairs<0, 512, true>(
        ranked.data(), got.data(), scratch.data(), counts.data(), 1024, base, no_scores);
    for (uint32_t i = 0; i < 512; ++i) {
        if (got[i] != (i == 511 ? flash_history::invalid : base + 513 + i)) {
            return 1;
        }
    }
    for (bool native : {false, true}) {
        ranked.fill(flash_history::invalid);
        ranked[0] = 901;
        ranked[1] = 55;
        if (native) {
            flash_history::compose_pairs<16416, 512, true>(
                ranked.data(), got.data(), scratch.data(), counts.data(), 1024, base, no_scores);
        } else {
            flash_history::compose_pairs<16416, 1024>(
                ranked.data(), got.data(), scratch.data(), counts.data(), 1024, base, no_scores);
        }
        if (got[0] != base + flash_pairs::gathered_row(55, 16416) ||
            got[1] != base + flash_pairs::gathered_row(901, 16416) ||
            !std::all_of(got.begin() + 2, got.end(), [](auto id) { return id == flash_history::invalid; })) {
            return 1;
        }
    }
    std::array<uint32_t, 640> merged{};
    auto ties = [](uint32_t) { return 0u; };
    for (uint32_t slot = 0; slot < 2; ++slot) {
        for (uint32_t start : {0u, 32u, 2496u, 5120u, 5248u, 51200u}) {
            for (uint32_t length : {31u, 63u, 128u, 2536u, 5120u}) {
                const uint32_t end = (start + length) / 64 * 64;
                for (uint32_t pos = start; pos < start + 5120; pos += 13) {
                    const uint32_t visible = pos < end ? (pos + 1) / 2 : 0;
                    std::iota(ranked.begin(), ranked.end(), 0u);
                    flash_history::attention_indices(
                        ranked.data(),
                        merged.data(),
                        scratch.data(),
                        counts.data(),
                        ties,
                        visible,
                        base,
                        slot,
                        start,
                        pos,
                        end);
                    std::vector<uint32_t> want;
                    if (pos >= end) {
                        want.push_back(slot * 5248 + start % 5248);
                    } else {
                        for (uint32_t i = std::max(128u, pos + 1) - 128; i <= pos; ++i) {
                            want.push_back(slot * 5248 + i % 5248);
                        }
                        for (uint32_t i = 0; i < std::min(512u, visible); ++i) {
                            want.push_back(base + i);
                        }
                    }
                    want.resize(640, 0xffffffffu);
                    if (!std::equal(want.begin(), want.end(), merged.begin())) {
                        std::cerr << "Mismatch at " << slot << " start " << start << " query " << pos << " end " << end
                                  << "\n";
                        return 1;
                    }
                }
            }
        }
    }
    std::cout << "Window and pair merge passed across two slots and 60 ranges\n";
    std::cout << "352 prefix and tie cases passed\n";
}
