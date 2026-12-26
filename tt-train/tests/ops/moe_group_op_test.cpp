// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tuple>
#include <vector>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/moe_group/moe_group.hpp"
#include "moe_test_utils.hpp"
#include "test_utils/moe_group_capacity.hpp"
#include "test_utils/program_cache.hpp"
#include "ttnn/tensor/host_buffer/functions.hpp"

namespace {

constexpr uint32_t kTileH = tt::constants::TILE_HEIGHT;
constexpr uint32_t kSentinel = 0xFFFFFFFFU;
constexpr uint16_t kKSlotSentinel = 0xFFFFU;

class MoeGroupTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ttml::autograd::ctx().open_device();
        ttml::autograd::ctx().set_seed(42);
    }
    static void TearDownTestSuite() {
        ttml::autograd::ctx().close_device();
    }
};

struct GroupReference {
    std::vector<float> grouped;         // [T_cap * H], row-major
    std::vector<float> grouped_scores;  // [T_cap]
    std::vector<uint32_t> k_slot;       // [T_cap]
    std::vector<uint32_t> counts;       // [e_local]
    std::vector<uint32_t> offsets;      // [e_local + 1]
    std::vector<uint32_t> plan;         // [T_cap]
};

// What moe_group must write: every local expert's rows in token order, packed from the start of the expert's slot,
// and a slot that ends at the next multiple of 32 rows. Every row no token owns is empty: plan holds the sentinel,
// the score is 0, k_slot holds its sentinel and the row of `grouped` is zero. The layout does not depend on how the
// op splits the tokens over cores.
GroupReference moe_group_reference(
    const xt::xarray<float>& dispatched,   // [D, B, S, H] (already bf16-roundtripped if needed)
    const xt::xarray<uint32_t>& metadata,  // [D, B, S, K]
    const xt::xarray<float>& scores,       // [D, B, S, K] (bf16-roundtripped)
    const std::vector<uint16_t>& local_expert_ids,
    uint32_t k,
    uint32_t t_cap) {
    const uint32_t D = static_cast<uint32_t>(dispatched.shape(0));
    const uint32_t B = static_cast<uint32_t>(dispatched.shape(1));
    const uint32_t S = static_cast<uint32_t>(dispatched.shape(2));
    const uint32_t H = static_cast<uint32_t>(dispatched.shape(3));
    const uint32_t E_local = static_cast<uint32_t>(local_expert_ids.size());
    const uint32_t total_rows = D * B * S;

    std::vector<uint32_t> counts(E_local, 0);
    std::vector<uint32_t> offsets(E_local + 1, 0);
    std::vector<uint32_t> plan(t_cap, kSentinel);
    std::vector<float> grouped_scores(t_cap, 0.0F);
    std::vector<uint32_t> k_slot(t_cap, kKSlotSentinel);
    std::vector<float> grouped(static_cast<size_t>(t_cap) * H, 0.0F);

    for (uint32_t e = 0; e < E_local; ++e) {
        const uint32_t leid = local_expert_ids[e];
        for (uint32_t t = 0; t < total_rows; ++t) {
            for (uint32_t ki = 0; ki < k; ++ki) {
                if (metadata.flat(t * k + ki) != leid) {
                    continue;
                }
                // The first pick that names the expert counts, as in the op.
                const uint32_t row = offsets[e] + counts[e];
                if (row < t_cap) {
                    plan[row] = t;
                    k_slot[row] = ki;
                    grouped_scores[row] = scores.flat(t * k + ki);
                    for (uint32_t hh = 0; hh < H; ++hh) {
                        grouped[static_cast<size_t>(row) * H + hh] = dispatched.flat(t * H + hh);
                    }
                }
                ++counts[e];
                break;
            }
        }
        offsets[e + 1] = tt::round_up(offsets[e] + counts[e], kTileH);
    }

    return GroupReference{
        std::move(grouped),
        std::move(grouped_scores),
        std::move(k_slot),
        std::move(counts),
        std::move(offsets),
        std::move(plan)};
}

// Build host inputs (dispatched + scores already bf16-roundtripped on the test
// device, so the host reference compares apples-to-apples against device output).
// Row-index broadcast, the default, makes a wrong row easy to read: row N holds the constant float(N). bf16 keeps
// those constants apart only up to 256 tokens, so a larger case passes DispatchedPattern::UniformRandom.
ttml::test_utils::moe::MoeHostInputs make_inputs(
    uint32_t D,
    uint32_t B,
    uint32_t S,
    uint32_t H,
    uint32_t E,
    uint32_t K,
    ttml::test_utils::moe::DispatchedPattern dispatched_pattern =
        ttml::test_utils::moe::DispatchedPattern::RowIndexBroadcast,
    uint32_t seed = 42U) {  // MoeHostInputConfig's default seed
    return ttml::test_utils::moe::make_moe_host_inputs({
        .D = D,
        .B = B,
        .S = S,
        .H = H,
        .E = E,
        .K = K,
        .dispatched_pattern = dispatched_pattern,
        .roundtrip_device = &ttml::autograd::ctx().get_device(),
        .seed = seed,
    });
}

// Host-side copies of the device op's outputs, as plain arrays.
struct DeviceOutputs {
    std::vector<float> grouped;         // [T_cap * H]
    std::vector<bfloat16> grouped_padded;  // [T_cap * W_padded]: the buffer row by row, tile padding included
    std::vector<float> grouped_scores;  // [T_cap]
    std::vector<uint32_t> k_slot;       // [T_cap]
    std::vector<uint32_t> counts;       // [E_local]
    std::vector<uint32_t> offsets;      // [E_local + 1]
    std::vector<uint32_t> plan;         // [T_cap]
    uint32_t T_cap{};
    uint32_t H{};
    uint32_t W_padded{};  // H rounded up to whole tiles
};

DeviceOutputs read_outputs(const ttml::metal::MoeGroupResult& result) {
    const auto& [grouped, grouped_scores, k_slot, counts, offsets, plan] = result;

    DeviceOutputs out;
    auto grouped_rm = ttnn::to_layout(grouped, ttnn::ROW_MAJOR_LAYOUT);
    auto grouped_xt = ttml::core::to_xtensor(grouped_rm);
    out.T_cap = static_cast<uint32_t>(grouped_xt.shape(2));
    out.H = static_cast<uint32_t>(grouped_xt.shape(3));
    out.grouped.assign(grouped_xt.begin(), grouped_xt.end());
    // to_xtensor drops the tile padding, so the buffer is also kept as the device holds it.
    const auto grouped_host = grouped.cpu(/*blocking=*/true);
    const auto grouped_tiles = tt::tt_metal::host_buffer::get_as<const bfloat16>(grouped_host);
    out.W_padded = tt::round_up(out.H, tt::constants::TILE_WIDTH);
    out.grouped_padded =
        untilize_nfaces(std::vector<bfloat16>(grouped_tiles.begin(), grouped_tiles.end()), out.T_cap, out.W_padded);

    auto gs_xt = ttml::core::to_xtensor(grouped_scores);
    out.grouped_scores.assign(gs_xt.begin(), gs_xt.end());

    auto ks_xt = ttml::core::to_xtensor<uint16_t>(k_slot);
    out.k_slot.assign(ks_xt.begin(), ks_xt.end());

    auto cnts_xt = ttml::core::to_xtensor<uint32_t>(counts);
    out.counts.assign(cnts_xt.begin(), cnts_xt.end());

    auto offs_xt = ttml::core::to_xtensor<uint32_t>(offsets);
    out.offsets.assign(offs_xt.begin(), offs_xt.end());

    auto plan_xt = ttml::core::to_xtensor<uint32_t>(plan);
    out.plan.assign(plan_xt.begin(), plan_xt.end());

    return out;
}

// Run the device op + return host-side outputs as plain arrays.
DeviceOutputs run_op(
    const ttml::test_utils::moe::MoeHostInputs& host, const std::vector<uint16_t>& local_expert_ids, uint32_t k) {
    auto& dev = ttml::autograd::ctx().get_device();
    const uint32_t E_local = static_cast<uint32_t>(local_expert_ids.size());

    auto dev_in = ttml::test_utils::moe::to_device_inputs(host, local_expert_ids, &dev);

    return read_outputs(ttml::metal::moe_group(
        dev_in.dispatched_bf16, dev_in.metadata_u16, dev_in.scores_bf16, dev_in.leids_u16, E_local, k));
}

// Whether two values hold the same bits. The op only moves values, so a float must keep its sign of zero and its
// NaN payload, which == would not tell.
template <typename T>
bool same_value_bits(const T& a, const T& b) {
    using Bytes = std::array<unsigned char, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
}

void expect_outputs_match_reference(
    const DeviceOutputs& out,
    const ttml::test_utils::moe::MoeHostInputs& host,
    const std::vector<uint16_t>& local_expert_ids,
    uint32_t k) {
    const uint32_t D = static_cast<uint32_t>(host.dispatched.shape(0));
    const uint32_t B = static_cast<uint32_t>(host.dispatched.shape(1));
    const uint32_t S = static_cast<uint32_t>(host.dispatched.shape(2));
    const uint32_t E_local = static_cast<uint32_t>(local_expert_ids.size());

    // host.dispatched is already bf16-roundtripped by make_inputs(), so it matches what the
    // device sees and can be fed straight into the reference.
    const auto& disp_rt = host.dispatched;

    const uint32_t t_cap = ttml::test_utils::moe_group_capacity_rows(E_local, k, D * B * S);
    auto ref = moe_group_reference(disp_rt, host.metadata, host.scores, local_expert_ids, k, t_cap);
    ASSERT_LE(ref.offsets.back(), t_cap) << "the slots must fit the buffer";

    ASSERT_EQ(out.T_cap, t_cap);
    EXPECT_EQ(out.counts, ref.counts);
    EXPECT_EQ(out.offsets, ref.offsets);
    // The tables are compared over the whole buffer and bit for bit: the op only moves values.
    const auto expect_same_entries = [](const auto& got, const auto& expected, const char* table) {
        ASSERT_EQ(got.size(), expected.size()) << table;
        uint32_t wrong = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!same_value_bits(got[i], expected[i]) && wrong++ < 8U) {
                ADD_FAILURE() << table << "[" << i << "] is " << got[i] << ", expected " << expected[i];
            }
        }
        EXPECT_EQ(wrong, 0U) << "entries of " << table << " that differ from the reference";
    };
    expect_same_entries(out.plan, ref.plan, "plan");
    expect_same_entries(out.k_slot, ref.k_slot, "k_slot");
    expect_same_entries(out.grouped_scores, ref.grouped_scores, "grouped_scores");
    // grouped: a row a token owns is that token's row of `dispatched` and the empty rows of a slot are zero (the
    // expert op and moe_ungroup's backward read whole slots). The tile padding past a row's H values is zero too:
    // the expert matmul reads whole tiles. Rows past the last slot are never written, so they are not compared.
    ASSERT_EQ(out.grouped.size(), ref.grouped.size());
    ASSERT_EQ(out.grouped_padded.size(), static_cast<size_t>(t_cap) * out.W_padded);
    const size_t row_bytes = out.H * sizeof(float);
    uint32_t wrong_rows = 0;
    uint32_t nonzero_padding = 0;
    for (uint32_t i = 0; i < ref.offsets.back(); ++i) {
        const size_t at = static_cast<size_t>(i) * out.H;
        if (std::memcmp(&out.grouped[at], &ref.grouped[at], row_bytes) != 0 && wrong_rows++ < 8U) {
            ADD_FAILURE() << "grouped row " << i << " plan=" << ref.plan[i];
        }
        for (uint32_t hh = out.H; hh < out.W_padded; ++hh) {
            nonzero_padding += static_cast<float>(out.grouped_padded[i * out.W_padded + hh]) != 0.0F ? 1U : 0U;
        }
    }
    EXPECT_EQ(wrong_rows, 0U) << "rows of grouped that differ from the reference";
    EXPECT_EQ(nonzero_padding, 0U) << "nonzero values in the tile padding of the slots' rows";
}

void check_against_reference(
    const ttml::test_utils::moe::MoeHostInputs& host, const std::vector<uint16_t>& local_expert_ids, uint32_t k) {
    expect_outputs_match_reference(run_op(host, local_expert_ids, k), host, local_expert_ids, k);
}

// check_against_reference that also returns where the op's six outputs were in DRAM.
std::vector<uint64_t> check_and_locate_outputs(
    const ttml::test_utils::moe::MoeHostInputs& host, const std::vector<uint16_t>& local_expert_ids, uint32_t k) {
    auto& dev = ttml::autograd::ctx().get_device();
    const auto e_local = static_cast<uint32_t>(local_expert_ids.size());
    const auto dev_in = ttml::test_utils::moe::to_device_inputs(host, local_expert_ids, &dev);
    const auto result = ttml::metal::moe_group(
        dev_in.dispatched_bf16, dev_in.metadata_u16, dev_in.scores_bf16, dev_in.leids_u16, e_local, k);
    expect_outputs_match_reference(read_outputs(result), host, local_expert_ids, k);
    return std::apply(
        [](const auto&... output) { return std::vector<uint64_t>{output.buffer()->address()...}; }, result);
}

// Replaces the random routing of `host`: token t picks the expert ids picks_of(t), K of them and all different.
template <typename PicksOf>
void set_routing(ttml::test_utils::moe::MoeHostInputs& host, PicksOf picks_of) {
    const auto k = static_cast<uint32_t>(host.metadata.shape(3));
    const auto tokens = static_cast<uint32_t>(host.metadata.size()) / k;
    for (uint32_t t = 0; t < tokens; ++t) {
        const std::vector<uint32_t> picks = picks_of(t);
        ASSERT_EQ(picks.size(), k);
        for (uint32_t ki = 0; ki < k; ++ki) {
            host.metadata.flat(t * k + ki) = picks[ki];
        }
    }
}

}  // namespace

TEST_F(MoeGroupTest, BasicShape) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 64;
    constexpr uint32_t E = 4, K = 2;
    const std::vector<uint16_t> leids = {0, 1};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

TEST_F(MoeGroupTest, LargerH) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 256;
    constexpr uint32_t E = 4, K = 2;
    const std::vector<uint16_t> leids = {0, 1};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

TEST_F(MoeGroupTest, NonTileAlignedH) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 80;
    constexpr uint32_t E = 4, K = 2;
    const std::vector<uint16_t> leids = {0, 1};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

// 20 values are 40 bytes: a row ends in the middle of a 16-byte word, so the zero-fill of its tail starts at an
// address the NoC cannot take.
TEST_F(MoeGroupTest, RowWidthNotAMultipleOf8) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 20;
    constexpr uint32_t E = 4, K = 2;
    const std::vector<uint16_t> leids = {0, 1};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

TEST_F(MoeGroupTest, ExpertZeroActive) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 64;
    constexpr uint32_t E = 4, K = 2;
    // local expert 5 is never present in metadata (E=4 → ids in [0,3]).
    const std::vector<uint16_t> leids = {0, 5};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

TEST_F(MoeGroupTest, AllTokensActiveForAllExperts) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 64;
    constexpr uint32_t E = 2, K = 2;  // K == E → every token hits both
    const std::vector<uint16_t> leids = {0, 1};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

TEST_F(MoeGroupTest, LargeELocal) {
    constexpr uint32_t D = 2, B = 1, S = 64, H = 64;
    constexpr uint32_t E = 64, K = 4;
    std::vector<uint16_t> leids;
    leids.reserve(32);
    for (uint16_t i = 0; i < 32; ++i) leids.push_back(i);
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

// No token reaches a local expert: every slot has no rows, no core has a row to move and every table row is empty.
TEST_F(MoeGroupTest, NoTokenIsLocal) {
    constexpr uint32_t D = 2, B = 1, S = 32, H = 64;
    constexpr uint32_t E = 4, K = 2;
    const std::vector<uint16_t> leids = {5, 6};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

// Slots of very different sizes: expert 0 gets every token, expert 1 every 17th, expert 2 a single one and expert 3
// none.
TEST_F(MoeGroupTest, UnevenRouting) {
    constexpr uint32_t D = 1, B = 2, S = 150, H = 64;
    constexpr uint32_t E = 8, K = 2;
    const std::vector<uint16_t> leids = {0, 1, 2, 3};
    auto host = make_inputs(D, B, S, H, E, K, ttml::test_utils::moe::DispatchedPattern::UniformRandom);
    set_routing(host, [](uint32_t t) -> std::vector<uint32_t> {
        if (t == 211U) {
            return {2U, 0U};
        }
        return {0U, t % 17U == 0U ? 1U : 5U};
    });
    check_against_reference(host, leids, K);
}

// 8 tokens, fewer than the cores that scan (one per tile-row of the buffer), so most of them scan nothing. Token t
// picks experts 2t + 1 and 31 - t: a local expert with an even id gets no row, and its slot of no rows sits in front
// of a slot with one.
TEST_F(MoeGroupTest, FewerTokensThanScanningCores) {
    constexpr uint32_t D = 1, B = 1, S = 8, H = 64;
    constexpr uint32_t E = 32, K = 2;
    std::vector<uint16_t> leids;
    leids.reserve(16);
    for (uint16_t i = 0; i < 16; ++i) leids.push_back(i);
    auto host = make_inputs(D, B, S, H, E, K);
    set_routing(host, [](uint32_t t) -> std::vector<uint32_t> { return {2U * t + 1U, 31U - t}; });
    check_against_reference(host, leids, K);
}

// 33 tokens that all reach all 4 experts: every slot holds 33 rows and 31 empty ones, the most that the buffer's
// extra tile per expert has to take.
TEST_F(MoeGroupTest, EverySlotEndsIn31EmptyRows) {
    constexpr uint32_t D = 1, B = 1, S = 33, H = 64;
    constexpr uint32_t E = 4, K = 4;
    const std::vector<uint16_t> leids = {0, 1, 2, 3};
    check_against_reference(make_inputs(D, B, S, H, E, K), leids, K);
}

// The buffer has 5 tile-rows, so 5 cores scan 25 tokens each. Core 0 has 7 rows for the expert, core 1 has 25: they
// start at row 7 of the slot and end at row 32, where the chunk they are staged in ends, so core 1 has nothing left
// to write at the end. Core 2 has 5 rows, from row 32 on.
TEST_F(MoeGroupTest, PieceEndsWhereItsChunkEnds) {
    constexpr uint32_t D = 1, B = 1, S = 124, H = 64;
    constexpr uint32_t E = 2, K = 1;
    const std::vector<uint16_t> leids = {0};
    auto host = make_inputs(D, B, S, H, E, K);
    set_routing(host, [](uint32_t t) -> std::vector<uint32_t> { return {t < 7U || (t >= 25U && t < 55U) ? 0U : 9U}; });
    check_against_reference(host, leids, K);
}

// Every core scans 75 tokens and each of them reaches both experts, so core c's rows of an expert start at row 75 * c
// of the slot: the starts run through every remainder mod 8, and every core's piece is longer than two of the chunks
// it is written in.
TEST_F(MoeGroupTest, EveryCoreStartsAtAnotherRemainder) {
    constexpr uint32_t D = 1, B = 1, H = 64;
    constexpr uint32_t E = 2, K = 2;
    const uint32_t S = 75U * ttml::test_utils::num_worker_cores();
    const std::vector<uint16_t> leids = {1, 0};
    check_against_reference(
        make_inputs(D, B, S, H, E, K, ttml::test_utils::moe::DispatchedPattern::UniformRandom), leids, K);
}

// Every core scans 1,025 tokens, one more than a block of the scan holds, and every token reaches the expert: what a
// core has staged at the end of its first block is carried into the second.
TEST_F(MoeGroupTest, MoreThanOneScanBlockPerCore) {
    constexpr uint32_t D = 1, B = 1, H = 32;
    constexpr uint32_t E = 1, K = 1;
    const uint32_t S = 1025U * ttml::test_utils::num_worker_cores();
    const std::vector<uint16_t> leids = {0};
    check_against_reference(
        make_inputs(D, B, S, H, E, K, ttml::test_utils::moe::DispatchedPattern::UniformRandom), leids, K);
}

// A launch that fills its slots, then a launch of the same shapes with a row here and there, into the buffers the
// first one left: nothing of the first launch may show, in the tables or in the empty rows of `grouped`. Expert 0
// gets every 13th token, one per scanning core, and expert 1 every 41st.
TEST_F(MoeGroupTest, FewRowsAfterAFullLaunch) {
    using ttml::test_utils::moe::DispatchedPattern;
    constexpr uint32_t D = 2, B = 1, S = 64, H = 64;
    constexpr uint32_t E = 2, K = 2;
    const std::vector<uint16_t> leids = {0, 1};
    const auto full =
        check_and_locate_outputs(make_inputs(D, B, S, H, E, K, DispatchedPattern::UniformRandom, 3U), leids, K);

    auto few = make_inputs(D, B, S, H, E, K, DispatchedPattern::UniformRandom, 7U);
    set_routing(few, [](uint32_t t) -> std::vector<uint32_t> {
        return {t % 13U == 3U ? 0U : 8U, t % 41U == 5U ? 1U : 9U};
    });
    EXPECT_EQ(check_and_locate_outputs(few, leids, K), full) << "the second launch must get the first one's buffers";
}

// ============================================================================
// Program-cache hits
// ============================================================================
// moe_group keys its programs on its attributes (e_local, k, D, B, S, H and T_cap) and on the specs of its four
// inputs, so a launch on new tensors of the same shapes reuses the program. Each test clears the cache so that its
// first launch builds the program, then launches again on new inputs while every tensor of the first launch stays
// alive: the hit must read the new inputs, write the new outputs and leave the first launch's outputs as they were.
// The two launches differ in every input: hidden rows and scores (seeds), routing (launch A draws K = 2 of E = 4
// experts per token, so about half the tokens reach each local expert; launch B has E = 2, so every token reaches
// both) and the local expert ids. So every output differs too, counts and offsets included.
// ============================================================================

namespace {

using ttml::test_utils::expect_new_buffer;

constexpr uint32_t kCacheTestELocal = 2U;
constexpr uint32_t kCacheTestK = 2U;

// moe_group splits the T_cap / 32 tile-rows of `grouped` over the cores, and the D * B * S tokens over the same cores
// in contiguous scan slices of ceil(tokens / cores). Returns the smallest S, a multiple of 32, for which there are more
// than twice as many tile-rows as cores, and not a multiple of the core count, so that split_work_to_cores hands out
// two core groups (two combined, writer and tilize kernels) on any grid; and for which the last core's scan slice is
// not empty, so that every core reads metadata and scores and scatters plan, grouped_scores and k_slot entries.
uint32_t two_core_group_s(uint32_t D, uint32_t B) {
    const uint32_t cores = ttml::test_utils::num_worker_cores();
    for (uint32_t s = kTileH;; s += kTileH) {
        const uint32_t tokens = D * B * s;
        const uint32_t tile_rows =
            ttml::test_utils::moe_group_capacity_rows(kCacheTestELocal, kCacheTestK, tokens) / kTileH;
        const uint32_t scan_slice = (tokens + cores - 1U) / cores;  // the scan runs on min(tile_rows, cores) cores
        if (tile_rows > 2U * cores && tile_rows % cores != 0U && (cores - 1U) * scan_slice < tokens) {
            return s;
        }
    }
}

ttml::metal::MoeGroupResult launch_moe_group(const ttml::test_utils::moe::MoeDeviceInputs& in) {
    return ttml::metal::moe_group(
        in.dispatched_bf16, in.metadata_u16, in.scores_bf16, in.leids_u16, kCacheTestELocal, kCacheTestK);
}

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Bit for bit: the rows of `grouped` past offsets[e_local] are never written, and whatever they hold must stay.
void expect_same_outputs(const DeviceOutputs& actual, const DeviceOutputs& expected) {
    EXPECT_TRUE(same_bits(actual.grouped, expected.grouped)) << "grouped";
    EXPECT_TRUE(same_bits(actual.grouped_scores, expected.grouped_scores)) << "grouped_scores";
    EXPECT_EQ(actual.k_slot, expected.k_slot) << "k_slot";
    EXPECT_EQ(actual.counts, expected.counts) << "counts";
    EXPECT_EQ(actual.offsets, expected.offsets) << "offsets";
    EXPECT_EQ(actual.plan, expected.plan) << "plan";
}

// Launch A builds the program. Launch B, on new inputs of the same shapes while every tensor of launch A stays alive,
// must reuse it.
void expect_cache_hit_with_fresh_tensors(uint32_t D, uint32_t B, uint32_t S, uint32_t H) {
    using ttml::test_utils::moe::DispatchedPattern;
    auto& device = ttml::test_utils::device_with_empty_program_cache();

    const std::vector<uint16_t> leids_a = {0, 1};
    const auto host_a = make_inputs(D, B, S, H, /*E=*/4U, kCacheTestK, DispatchedPattern::UniformRandom, 1001U);
    const auto in_a = ttml::test_utils::moe::to_device_inputs(host_a, leids_a, &device);
    const auto entries_before_miss = device.num_program_cache_entries();
    const auto out_a = launch_moe_group(in_a);
    ASSERT_GT(device.num_program_cache_entries(), entries_before_miss) << "launch A must build a program";
    const auto values_a = read_outputs(out_a);
    {
        SCOPED_TRACE("launch A");
        expect_outputs_match_reference(values_a, host_a, leids_a, kCacheTestK);
    }

    const std::vector<uint16_t> leids_b = {1, 0};
    const auto host_b = make_inputs(D, B, S, H, /*E=*/2U, kCacheTestK, DispatchedPattern::UniformRandom, 2002U);
    const auto in_b = ttml::test_utils::moe::to_device_inputs(host_b, leids_b, &device);
    const auto entries_before_hit = device.num_program_cache_entries();
    const auto out_b = launch_moe_group(in_b);
    EXPECT_EQ(device.num_program_cache_entries(), entries_before_hit) << "launch B must reuse launch A's program";
    expect_new_buffer(in_a.dispatched_bf16, in_b.dispatched_bf16, "dispatched");
    expect_new_buffer(in_a.metadata_u16, in_b.metadata_u16, "metadata");
    expect_new_buffer(in_a.scores_bf16, in_b.scores_bf16, "scores");
    expect_new_buffer(in_a.leids_u16, in_b.leids_u16, "local_expert_ids");
    expect_new_buffer(std::get<0>(out_a), std::get<0>(out_b), "grouped");
    expect_new_buffer(std::get<1>(out_a), std::get<1>(out_b), "grouped_scores");
    expect_new_buffer(std::get<2>(out_a), std::get<2>(out_b), "k_slot");
    expect_new_buffer(std::get<3>(out_a), std::get<3>(out_b), "counts");
    expect_new_buffer(std::get<4>(out_a), std::get<4>(out_b), "offsets");
    expect_new_buffer(std::get<5>(out_a), std::get<5>(out_b), "plan");
    {
        SCOPED_TRACE("launch B");
        expect_outputs_match_reference(read_outputs(out_b), host_b, leids_b, kCacheTestK);
    }

    SCOPED_TRACE("launch A's outputs after launch B");
    expect_same_outputs(read_outputs(out_a), values_a);
}

}  // namespace

TEST_F(MoeGroupTest, CacheHitFreshTensorsTwoCoreGroups) {
    constexpr uint32_t D = 1, B = 1, H = 64;
    expect_cache_hit_with_fresh_tensors(D, B, two_core_group_s(D, B), H);
}

TEST_F(MoeGroupTest, CacheHitFreshTensorsPartialGrid) {
    // NonTileAlignedH's H, and tokens for two tile-rows more than a column of the grid has cores: a single core group
    // on one full column and the start of the next.
    const auto grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
    expect_cache_hit_with_fresh_tensors(/*D=*/1, /*B=*/1, /*S=*/16U * static_cast<uint32_t>(grid.y), /*H=*/80);
}
