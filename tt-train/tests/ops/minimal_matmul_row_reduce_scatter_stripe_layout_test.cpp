// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <vector>

#include "metal/ops/minimal_matmul_row_reduce_scatter_async/device/stripe_layout.hpp"

namespace {
using ttml::metal::ops::minimal_matmul_row_reduce_scatter_async::assign_producers;
using ttml::metal::ops::minimal_matmul_row_reduce_scatter_async::make_stripe_layout;
using ttml::metal::ops::minimal_matmul_row_reduce_scatter_async::StripeLayout;

const std::vector<uint32_t> kRingSizes = {2, 3, 4, 8};
const std::vector<uint32_t> kCoreCounts = {1, 4, 11};
const std::vector<uint32_t> kStripeTiles = {1, 3, 9, 65};
const std::vector<uint32_t> kNTiles = {1, 13, 128};
const std::vector<uint32_t> kBlockTiles = {1, 3, 8};

void expect_steps_cover_output_once(const StripeLayout& layout, uint32_t ring_index) {
    const uint32_t M_tiles = layout.stripe_tiles * layout.ring_size;
    std::vector<uint32_t> owners(static_cast<size_t>(M_tiles) * layout.N_tiles, 0);
    for (uint32_t step = 0; step < layout.ring_size; ++step) {
        for (uint32_t nb = 0; nb < layout.N_blocks; ++nb) {
            const uint32_t dir = mmrs::block_direction(nb, layout.num_dirs);
            const uint32_t stripe = mmrs::step_stripe(step, ring_index, layout.ring_size, dir);
            for (uint32_t mc = 0; mc < layout.m_cores; ++mc) {
                for (uint32_t nc = 0; nc < layout.n_cores; ++nc) {
                    const mmrs::Span m_piece = layout.m_piece(mc);
                    const mmrs::Span n_piece = layout.n_piece(nc);
                    ASSERT_LE(m_piece.size, layout.m_piece_tiles);
                    ASSERT_LE(n_piece.size, layout.n_piece_tiles);
                    const mmrs::Span n = layout.n_block(nc, nb);
                    ASSERT_LE(n.size, mmrs::balanced_span(nb, layout.n_piece_tiles, layout.N_blocks).size);
                    for (uint32_t mb = 0; mb < layout.M_blocks; ++mb) {
                        const mmrs::Span m = mmrs::clip(layout.m_block(mb), m_piece.size);
                        for (uint32_t r = 0; r < m.size; ++r) {
                            for (uint32_t c = 0; c < n.size; ++c) {
                                const uint32_t row = (stripe * layout.stripe_tiles) + m_piece.start + m.start + r;
                                const uint32_t col = n_piece.start + n.start + c;
                                owners.at((static_cast<size_t>(row) * layout.N_tiles) + col)++;
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t t = 0; t < owners.size(); ++t) {
        ASSERT_EQ(owners[t], 1U) << "tile " << t << " was produced " << owners[t] << " times";
    }
}
}  // namespace

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, BalancedSpansTileTheRange) {
    for (const uint32_t total : {0U, 1U, 7U, 8U, 13U, 128U}) {
        for (const uint32_t parts : {1U, 2U, 3U, 10U, 11U}) {
            uint32_t next = 0;
            for (uint32_t i = 0; i < parts; ++i) {
                const mmrs::Span s = mmrs::balanced_span(i, total, parts);
                ASSERT_EQ(s.start, next);
                ASSERT_LE(s.size, (total + parts - 1) / parts);
                next += s.size;
            }
            ASSERT_EQ(next, total);
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, RingStepsChainAndEndOnOwnStripe) {
    for (const uint32_t r : kRingSizes) {
        for (uint32_t d = 0; d < r; ++d) {
            for (const uint32_t dir : {mmrs::kForward, mmrs::kBackward}) {
                std::set<uint32_t> seen;
                for (uint32_t t = 0; t < r; ++t) {
                    seen.insert(mmrs::step_stripe(t, d, r, dir));
                }
                EXPECT_EQ(seen.size(), r) << "ring " << r << " device " << d << " dir " << dir;
                EXPECT_EQ(mmrs::step_stripe(r - 1, d, r, dir), d);
                const uint32_t next = dir == mmrs::kForward ? (d + 1) % r : (d + r - 1) % r;
                for (uint32_t t = 0; t + 1 < r; ++t) {
                    EXPECT_EQ(mmrs::step_stripe(t + 1, next, r, dir), mmrs::step_stripe(t, d, r, dir));
                }
            }
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, DirectionsSplitTheNBlocks) {
    for (const uint32_t num_dirs : {1U, 2U}) {
        for (uint32_t N_blocks = 1; N_blocks <= 7; ++N_blocks) {
            std::vector<uint32_t> hits(N_blocks, 0);
            for (const uint32_t dir : {mmrs::kForward, mmrs::kBackward}) {
                for (uint32_t i = 0; i < mmrs::blocks_in_direction(N_blocks, num_dirs, dir); ++i) {
                    const uint32_t nb = mmrs::nth_block_in_direction(i, num_dirs, dir);
                    ASSERT_LT(nb, N_blocks);
                    EXPECT_EQ(mmrs::block_direction(nb, num_dirs), dir);
                    hits[nb]++;
                }
            }
            for (uint32_t nb = 0; nb < N_blocks; ++nb) {
                EXPECT_EQ(hits[nb], 1U) << "num_dirs " << num_dirs << " N_blocks " << N_blocks << " nb " << nb;
            }
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, StepsCoverEveryOutputTileOnce) {
    for (const uint32_t r : kRingSizes) {
        for (const uint32_t stripe_tiles : kStripeTiles) {
            for (const uint32_t N_tiles : kNTiles) {
                for (const uint32_t cores : kCoreCounts) {
                    for (const uint32_t block : kBlockTiles) {
                        for (const uint32_t num_dirs : {1U, 2U}) {
                            for (const bool narrow : {false, true}) {
                                const StripeLayout layout = make_stripe_layout(
                                    stripe_tiles * r, N_tiles, r, cores, cores + 1, block, block, num_dirs, narrow);
                                SCOPED_TRACE(
                                    testing::Message()
                                    << "ring " << r << " stripe " << stripe_tiles << " N " << N_tiles << " cores "
                                    << cores << " block " << block << " dirs " << num_dirs << " narrow " << narrow);
                                expect_steps_cover_output_once(layout, r - 1);
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, NarrowFirstPieceTakesAColumnPerBlock) {
    struct Case {
        uint32_t N_tiles;
        uint32_t n_cores;
        uint32_t n_piece_tiles;
        uint32_t n_first;
    };
    for (const Case& c : {Case{128, 11, 12, 10}, Case{128, 10, 13, 11}, Case{344, 11, 32, 28}}) {
        SCOPED_TRACE(testing::Message() << "N " << c.N_tiles << " cores " << c.n_cores);
        const StripeLayout plain = make_stripe_layout(4 * 32, c.N_tiles, 4, 10, c.n_cores, 8, 8, 2);
        const StripeLayout narrow = make_stripe_layout(4 * 32, c.N_tiles, 4, 10, c.n_cores, 8, 8, 2, true);
        EXPECT_EQ(plain.n_piece_tiles, c.n_piece_tiles);
        EXPECT_EQ(narrow.n_piece_tiles, c.n_piece_tiles);
        EXPECT_EQ(narrow.N_blocks, plain.N_blocks);
        EXPECT_EQ(narrow.n_piece(0).size, c.n_first);
        for (uint32_t nb = 0; nb < narrow.N_blocks; ++nb) {
            EXPECT_EQ(
                narrow.n_block(0, nb).size + 1, mmrs::balanced_span(nb, narrow.n_piece_tiles, narrow.N_blocks).size);
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, ProducersSplitOverSenders) {
    for (const uint32_t cores : {1U, 8U, 110U}) {
        for (const uint32_t senders : {1U, 2U, 4U}) {
            const auto producers = assign_producers(cores, senders);
            ASSERT_EQ(producers.size(), senders);
            std::vector<uint32_t> hits(cores, 0);
            for (const auto& list : producers) {
                EXPECT_LE(list.size(), producers.front().size());
                for (const uint32_t core : list) {
                    hits.at(core)++;
                }
            }
            for (uint32_t core = 0; core < cores; ++core) {
                EXPECT_EQ(hits[core], 1U);
            }
        }
    }
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, StagesInL1WhenTheMatmulOutlastsTheSendersSweep) {
    const StripeLayout alternating = make_stripe_layout(512, 128, 8, 10, 12, 8, 8, 2);
    ASSERT_EQ(alternating.M_blocks, 1U);
    ASSERT_GT(alternating.N_blocks, 1U);
    EXPECT_FALSE(alternating.stages_in_l1(16, 60, 2));
    EXPECT_TRUE(alternating.stages_in_l1(30, 60, 2));
    EXPECT_FALSE(alternating.stages_in_l1(14, 60, 4));
    EXPECT_TRUE(alternating.stages_in_l1(16, 60, 4));

    const StripeLayout two_m_blocks = make_stripe_layout(512, 128, 4, 10, 12, 8, 8, 2);
    ASSERT_EQ(two_m_blocks.M_blocks, 2U);
    EXPECT_FALSE(two_m_blocks.stages_in_l1(16, 60, 2));
    EXPECT_TRUE(two_m_blocks.stages_in_l1(30, 60, 2));

    const StripeLayout one_way = make_stripe_layout(512, 128, 8, 10, 12, 8, 8, 1);
    EXPECT_FALSE(one_way.stages_in_l1(32, 60, 2));
    EXPECT_TRUE(one_way.stages_in_l1(60, 60, 2));
}

TEST(MinimalMatmulRowReduceScatterStripeLayoutTest, RejectsRowsThatDoNotSplitOverTheRing) {
    EXPECT_ANY_THROW(make_stripe_layout(10, 8, 4, 10, 11, 8, 8, 1));
}
