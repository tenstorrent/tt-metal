// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include <gtest/gtest.h>

#include <internal/disaggregation/layer_ack_decoder.hpp>

namespace tt::tt_metal::internal {

namespace {

const DecodedAck& decoded(const DecodeResult& r) { return std::get<DecodedAck>(r); }

}  // namespace

TEST(LayerAckDecoder, DenseRankLabelsTheGlobalLayerFromTheCounter) {
    LayerAckDecoder decoder(LayerAckLayout{/*first_record=*/16, /*record_count=*/15, {}});
    const AckIdentity chunk0{3, 0, 5120};
    for (uint32_t i = 0; i < 15; ++i) {
        const auto l = decoded(decoder.decode(chunk0));
        EXPECT_EQ(l.layer, 16u + i);
        EXPECT_EQ(l.identity, chunk0);
    }
    const AckIdentity chunk1{3, 5120, 10240};
    const auto l = decoded(decoder.decode(chunk1));
    EXPECT_EQ(l.layer, 16u);
    EXPECT_EQ(l.identity, chunk1);
}

TEST(LayerAckDecoder, HybridRankMapsAckIndexToTheGlobalLayer) {
    LayerAckDecoder decoder(LayerAckLayout{/*first_record=*/3, /*record_count=*/3, {15, 19, 23}});
    const AckIdentity id{0, 0, 128};
    EXPECT_EQ(decoded(decoder.decode(id)).layer, 15u);
    EXPECT_EQ(decoded(decoder.decode(id)).layer, 19u);
    EXPECT_EQ(decoded(decoder.decode(id)).layer, 23u);
    EXPECT_EQ(decoded(decoder.decode(AckIdentity{1, 0, 128})).layer, 15u);
}

TEST(LayerAckDecoder, AnIdentityChangeMidChunkIsADesync) {
    LayerAckDecoder decoder(LayerAckLayout{0, 4, {}});
    const AckIdentity a{0, 0, 128};
    const AckIdentity b{1, 0, 128};
    decoder.decode(a);
    decoder.decode(a);
    const auto r = decoder.decode(b);  // record 2 of 4: a record of chunk a was lost
    ASSERT_TRUE(std::holds_alternative<LostAckRecord>(r));
    EXPECT_EQ(std::get<LostAckRecord>(r).slice_idx, 2u);
    EXPECT_EQ(std::get<LostAckRecord>(r).record, 2u);
    EXPECT_EQ(std::get<LostAckRecord>(r).identity, b);
}

TEST(LayerAckDecoder, AnIdentityChangeOnTheChunkBoundaryIsNormal) {
    LayerAckDecoder decoder(LayerAckLayout{0, 2, {}});
    decoder.decode(AckIdentity{0, 0, 128});
    decoder.decode(AckIdentity{0, 0, 128});
    EXPECT_TRUE(std::holds_alternative<DecodedAck>(decoder.decode(AckIdentity{5, 128, 256})));
}

// A packed forward acks every chunk on a layer before the next layer.
TEST(LayerAckDecoder, PackedChunksInterleaveLayerByLayer) {
    LayerAckDecoder decoder(LayerAckLayout{/*first_record=*/3, /*record_count=*/3, {15, 19, 23}, /*open_chunks=*/4});
    const std::vector<AckIdentity> chunks{{0, 0, 128}, {1, 0, 128}, {2, 128, 256}, {3, 0, 128}};
    for (int forward = 0; forward < 2; ++forward) {
        for (const uint32_t layer : {15u, 19u, 23u}) {
            for (const auto& chunk : chunks) {
                const auto l = decoded(decoder.decode(chunk));
                EXPECT_EQ(l.layer, layer);
                EXPECT_EQ(l.identity, chunk);
            }
        }
    }
}

// A lost record shows when a later-started chunk gets ahead of its chunk.
TEST(LayerAckDecoder, AChunkGettingAheadOfAnOlderOneIsADesync) {
    LayerAckDecoder decoder(LayerAckLayout{0, /*record_count=*/3, {}, /*open_chunks=*/2});
    const AckIdentity a{0, 0, 128};
    const AckIdentity b{1, 0, 128};
    decoder.decode(a);
    decoder.decode(b);
    const auto r = decoder.decode(b);  // a's second record was lost: b is ahead of a
    ASSERT_TRUE(std::holds_alternative<LostAckRecord>(r));
    EXPECT_EQ(std::get<LostAckRecord>(r).slice_idx, 1u);
    EXPECT_EQ(std::get<LostAckRecord>(r).record, 2u);
    EXPECT_EQ(std::get<LostAckRecord>(r).identity, b);
}

// A chunk short a record blocks the next chunk start, even with open slots to spare.
TEST(LayerAckDecoder, AChunkStartingBesideAShortOneIsADesync) {
    LayerAckDecoder decoder(LayerAckLayout{0, /*record_count=*/3, {}, /*open_chunks=*/4});
    const AckIdentity a{3, 0, 128};
    decoder.decode(a);
    decoder.decode(a);  // a's third record was lost
    const auto r = decoder.decode(AckIdentity{3, 128, 256});
    ASSERT_TRUE(std::holds_alternative<LostAckRecord>(r));
    EXPECT_EQ(std::get<LostAckRecord>(r).slice_idx, 2u);
    EXPECT_EQ(std::get<LostAckRecord>(r).record, 2u);
}

// A chunk may send several records on one layer (an MTP level and its aliases) before the next chunk's.
TEST(LayerAckDecoder, AChunkMaySendSeveralRecordsBeforeTheNextChunk) {
    LayerAckDecoder decoder(LayerAckLayout{0, /*record_count=*/3, {}, /*open_chunks=*/2});
    const AckIdentity a{0, 0, 128};
    const AckIdentity b{1, 0, 128};
    for (const auto& id : {a, b, a, a, b, b}) {
        EXPECT_TRUE(std::holds_alternative<DecodedAck>(decoder.decode(id)));
    }
}

// An empty position's record (slot kInvalidSlot) is skipped without counting, packed or not.
TEST(LayerAckDecoder, AnEmptyPositionsRecordIsSkipped) {
    const AckIdentity none{kInvalidSlot, 0, 0};
    LayerAckDecoder decoder(LayerAckLayout{0, /*record_count=*/2, {}, /*open_chunks=*/2});
    const AckIdentity a{0, 0, 128};
    EXPECT_EQ(decoded(decoder.decode(a)).layer, 0u);
    EXPECT_TRUE(std::holds_alternative<EmptyChunkAck>(decoder.decode(none)));
    EXPECT_EQ(decoded(decoder.decode(a)).layer, 1u);
    EXPECT_TRUE(std::holds_alternative<EmptyChunkAck>(decoder.decode(none)));
    EXPECT_EQ(decoded(decoder.decode(AckIdentity{1, 0, 128})).layer, 0u);
    // Skipped records take no record index: after a, a and b, the next record is index 3.
    EXPECT_TRUE(std::holds_alternative<EmptyChunkAck>(decoder.decode(none)));
    const auto bad = decoder.decode(AckIdentity{2, 64, 64});
    ASSERT_TRUE(std::holds_alternative<MalformedAckRecord>(bad));
    EXPECT_EQ(std::get<MalformedAckRecord>(bad).record, 3u);
    LayerAckDecoder unpacked(LayerAckLayout{0, /*record_count=*/2, {}});
    EXPECT_TRUE(std::holds_alternative<EmptyChunkAck>(unpacked.decode(none)));
    EXPECT_EQ(decoded(unpacked.decode(a)).layer, 0u);
}

// An empty or inverted range, or kInvalidSlot with any range but [0, 0), is malformed, packed or not.
TEST(LayerAckDecoder, ARecordNamingNeitherAChunkNorAnEmptyPositionIsMalformed) {
    for (const uint32_t open_chunks : {1u, 2u}) {
        for (const AckIdentity bad :
             {AckIdentity{0, 0, 0},
              AckIdentity{2, 256, 256},
              AckIdentity{2, 256, 128},
              AckIdentity{kInvalidSlot, 128, 256},
              AckIdentity{kInvalidSlot, kInvalidSlot, kInvalidSlot}}) {
            LayerAckDecoder decoder(LayerAckLayout{0, /*record_count=*/2, {}, open_chunks});
            EXPECT_EQ(decoded(decoder.decode(AckIdentity{0, 0, 128})).layer, 0u);
            const auto r = decoder.decode(bad);
            ASSERT_TRUE(std::holds_alternative<MalformedAckRecord>(r));
            EXPECT_EQ(std::get<MalformedAckRecord>(r).record, 1u);
            EXPECT_EQ(std::get<MalformedAckRecord>(r).identity, bad);
        }
    }
}

TEST(LayerAckDecoder, TaggedRecordCatchesUniformReplayBeforeItCanCountAsTheNextLayer) {
    const TaggedAckRecord first{{12, 2560, 2561}, 0, 26};
    for (auto second :
         {first,
          TaggedAckRecord{first.identity, 0, 27},
          TaggedAckRecord{first.identity, 2, 27},
          TaggedAckRecord{first.identity, 1, 28},
          TaggedAckRecord{first.identity, 27, 27}}) {
        LayerAckDecoder decoder({.record_count = 26, .layer_ids = {}});
        EXPECT_EQ(decoded(decoder.decode_tagged(first, 26)).layer, 0u);
        const auto result = decoder.decode_tagged(second, 27);
        ASSERT_TRUE(std::holds_alternative<AckTagMismatch>(result));
        const auto& bad = std::get<AckTagMismatch>(result);
        EXPECT_EQ(bad.expected_sequence, 27u);
        if (second.sequence == 27) {
            EXPECT_EQ(bad.expected_layer, 1u);
        }
    }
}

TEST(LayerAckDecoder, TaggedSecondRankChecksWarmupOffsetAndDoesNotAcceptAReplayedRange) {
    const AckIdentity chunk{7, 1047040, 1048512};
    LayerAckDecoder decoder({.first_record = 26, .record_count = 26, .layer_ids = {}});
    for (uint32_t layer = 26; layer < 52; ++layer) {
        EXPECT_EQ(decoded(decoder.decode_tagged({chunk, layer, layer}, layer)).layer, layer);
    }
    EXPECT_TRUE(std::holds_alternative<AckTagMismatch>(decoder.decode_tagged({chunk, 26, 26}, 52)));
    LayerAckDecoder other_rank({.first_record = 26, .record_count = 26, .layer_ids = {}});
    EXPECT_TRUE(std::holds_alternative<AckTagMismatch>(other_rank.decode_tagged({chunk, 0, 26}, 26)));
}

TEST(LayerAckDecoder, TaggedDenseRanksAcceptAFullPackThenAShortFinalPackAndSlotReuse) {
    constexpr uint32_t chunk = 2560;
    constexpr uint32_t slot = 15;
    constexpr uint32_t depth = 1u << 20;
    for (const uint32_t first : {0u, 26u}) {
        LayerAckDecoder decoder({.first_record = first, .record_count = 26, .layer_ids = {}, .open_chunks = 4});
        uint32_t sequence = 104;  // One four-chunk warmup was already drained on this rank.
        auto forward = [&](uint32_t start, uint32_t end) {
            for (uint32_t layer = first; layer < first + 26; ++layer) {
                for (uint32_t pos = start; pos < end; pos += chunk) {
                    const AckIdentity identity{slot, pos, std::min(pos + chunk, end)};
                    const auto result = decoder.decode_tagged({identity, layer, sequence}, sequence);
                    ASSERT_TRUE(std::holds_alternative<DecodedAck>(result));
                    EXPECT_EQ(decoded(result).layer, layer);
                    EXPECT_EQ(decoded(result).identity, identity);
                    ++sequence;
                }
            }
        };
        forward(404 * chunk, 408 * chunk);
        forward(408 * chunk, depth);
        forward(0, 1);
        EXPECT_EQ(sequence, 104u + 26u * (4 + 2 + 1));
        const auto stale = decoder.decode_tagged({{slot, 0, 1}, first, sequence - 26}, sequence);
        ASSERT_TRUE(std::holds_alternative<AckTagMismatch>(stale));
        EXPECT_EQ(std::get<AckTagMismatch>(stale).expected_sequence, sequence);
    }
}

TEST(LayerAckDecoder, TaggedEmptyLaneStillRequiresTheNextPhysicalSequence) {
    LayerAckDecoder decoder({.record_count = 26, .layer_ids = {}, .open_chunks = 4});
    const AckIdentity empty{kInvalidSlot, 0, 0};
    const auto lost = decoder.decode_tagged({empty, 0, 1}, 0);
    EXPECT_TRUE(std::holds_alternative<AckTagMismatch>(lost));
}

TEST(LayerAckDecoder, TaggedPackHandlesSparseLayersEmptyPositionsAndRingCounterWrap) {
    LayerAckDecoder decoder({.record_count = 2, .layer_ids = {31, 35}, .open_chunks = 4});
    const AckIdentity packed[] = {{5, 0, 2560}, {kInvalidSlot, 0, 0}, {5, 2560, 5120}, {1, 0, 1}};
    uint32_t sequence = UINT32_MAX - 2;
    for (const uint32_t layer : {31u, 35u}) {
        for (const auto& identity : packed) {
            const auto result = decoder.decode_tagged({identity, layer, sequence}, sequence);
            if (identity.slot_id == kInvalidSlot) {
                EXPECT_TRUE(std::holds_alternative<EmptyChunkAck>(result));
            } else {
                EXPECT_EQ(decoded(result).layer, layer);
                EXPECT_EQ(decoded(result).identity, identity);
            }
            ++sequence;
        }
    }
    EXPECT_EQ(sequence, 5u);
}

}  // namespace tt::tt_metal::internal
