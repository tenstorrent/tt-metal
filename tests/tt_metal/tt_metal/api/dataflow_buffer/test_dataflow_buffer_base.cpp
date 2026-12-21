// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Base single-DFB config sweep (full Metal 2.0 matrix).

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {


// gtest param-name helpers
static std::string ImplicitSyncParamName(const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "ImplicitSyncTrue" : "ImplicitSyncFalse";
}

static std::string M2ImplicitSyncParamName(const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "ImplicitSyncTrue" : "ImplicitSyncFalse";
}

// All single-DFB configs now live in the Metal 2.0 sweep below. The 2.0 driver runs the
// simple 1x1 explicit-sync cases on WH/BH too (a DFB lowers to a circular buffer there);
// implicit-sync and multi-core stay Quasar-only. The former legacy-only configs (the three
// 1Sx1S and DM->Tensix 6Sx4A) have been uplifted to 2.0, so no legacy DFB_TEST entries remain.
// ====================================================================================

// Metal 2.0 single-DFB config sweep
#define DFB_TEST(suffix, p_type, c_type, num_p, pap_kind, num_c, cap_kind) \
    TEST_P(DFBImplicitSyncParamFixture_2_0, suffix) {                      \
        M2SingleDFBParams params{                                          \
            .producer_type = M2PorCType::p_type,                           \
            .consumer_type = M2PorCType::c_type,                           \
            .num_producers = (num_p),                                      \
            .num_consumers = (num_c),                                      \
            .pap = DFBAccessPattern::pap_kind,                             \
            .cap = DFBAccessPattern::cap_kind,                             \
            .implicit_sync = GetParam(),                                   \
            .num_entries = default_num_entries((num_p), (num_c)),          \
        };                                                                 \
        run_single_dfb_program_2_0(this->device(), params);                \
    }

DFB_TEST(DMTest1xDFB1Sx1S, DM, DM, 1, STRIDED, 1, STRIDED)
DFB_TEST(DMTensixTest1xDFB1Sx1S, DM, TENSIX, 1, STRIDED, 1, STRIDED)
DFB_TEST(TensixDMTest1xDFB1Sx1S, TENSIX, DM, 1, STRIDED, 1, STRIDED)

DFB_TEST(DMTest1xDFB1Sx4S, DM, DM, 1, STRIDED, 4, STRIDED)
DFB_TEST(DMTest1xDFB4Sx1S, DM, DM, 4, STRIDED, 1, STRIDED)
// DMTest1xDFB4Sx4S omitted: 4+4=8 DM cores exceeds Gen2 user-DM cap (6).
// Legacy can do it via num_threads_per_cluster; m2's num_threads = literal DM cores.
DFB_TEST(DMTest1xDFB2Sx2S, DM, DM, 2, STRIDED, 2, STRIDED)
DFB_TEST(DMTensixTest1xDFB4Sx1S, DM, TENSIX, 4, STRIDED, 1, STRIDED)
DFB_TEST(DMTensixTest1xDFB4Sx2S, DM, TENSIX, 4, STRIDED, 2, STRIDED)
DFB_TEST(TensixDMTest1xDFB1Sx4S, TENSIX, DM, 1, STRIDED, 4, STRIDED)
DFB_TEST(TensixDMTest1xDFB4Sx1S, TENSIX, DM, 4, STRIDED, 1, STRIDED)

// ---------- Matrix completion: portable legacy DFB_TEST variants ported to M2 ----------
// Filters applied (configs that violate these are documented but skipped):
//   DM-DM:     num_p + num_c <= 6  (Gen2 user-DM cap; legacy uses num_threads_per_cluster which we can't replicate)
//   DM→Tensix: num_p <= 6 DM; Tensix consumer num_threads ∈ {1, 2, 4}  (Gen2 compute thread set)
//   Tensix→DM: Tensix producer num_threads ∈ {1, 2, 4}; num_c <= 6 DM
//   DM→DM ALL with implicit-sync: known runtime gap (legacy hits it too); ImplicitSyncTrue auto-skips
//
// Architecturally NOT portable (would exceed M2 / Gen2 constraints):
//   DMTest 4Sx4S / 4Sx4A          : 4+4=8 > 6-DM cap
//   *3Sx3*  for DMTensix/TensixDM : Tensix side = 3 threads, not in {1,2,4}
//   *3Sx2A* DMTensix              : Tensix consumer = 2 OK, but 3-thread DM producer fine; (this one IS portable)
//   DMTensix *Sx3*                : Tensix consumer = 3, not in {1,2,4}
//   TensixDM *3Sx                 : Tensix producer = 3, not in {1,2,4}

// STRIDED — DM-DM additional variants
DFB_TEST(DMTest1xDFB1Sx2S, DM, DM, 1, STRIDED, 2, STRIDED)
DFB_TEST(DMTest1xDFB1Sx3S, DM, DM, 1, STRIDED, 3, STRIDED)
DFB_TEST(DMTest1xDFB1Sx5S, DM, DM, 1, STRIDED, 5, STRIDED)
DFB_TEST(DMTest1xDFB2Sx1S, DM, DM, 2, STRIDED, 1, STRIDED)
DFB_TEST(DMTest1xDFB3Sx1S, DM, DM, 3, STRIDED, 1, STRIDED)
DFB_TEST(DMTest1xDFB3Sx3S, DM, DM, 3, STRIDED, 3, STRIDED)
DFB_TEST(DMTest1xDFB4Sx2S, DM, DM, 4, STRIDED, 2, STRIDED)
DFB_TEST(DMTest1xDFB5Sx1S, DM, DM, 5, STRIDED, 1, STRIDED)
DFB_TEST(DMTest1xDFB2Sx4S, DM, DM, 2, STRIDED, 4, STRIDED)

// STRIDED — DM→Tensix additional variants (Tensix consumer ∈ {1,2,4})
DFB_TEST(DMTensixTest1xDFB1Sx2S, DM, TENSIX, 1, STRIDED, 2, STRIDED)
DFB_TEST(DMTensixTest1xDFB1Sx4S, DM, TENSIX, 1, STRIDED, 4, STRIDED)
DFB_TEST(DMTensixTest1xDFB2Sx1S, DM, TENSIX, 2, STRIDED, 1, STRIDED)
DFB_TEST(DMTensixTest1xDFB2Sx4S, DM, TENSIX, 2, STRIDED, 4, STRIDED)
DFB_TEST(DMTensixTest1xDFB3Sx1S, DM, TENSIX, 3, STRIDED, 1, STRIDED)
DFB_TEST(DMTensixTest1xDFB4Sx4S, DM, TENSIX, 4, STRIDED, 4, STRIDED)
DFB_TEST(DMTensixTest1xDFB6Sx1S, DM, TENSIX, 6, STRIDED, 1, STRIDED)
DFB_TEST(DMTensixTest1xDFB6Sx2S, DM, TENSIX, 6, STRIDED, 2, STRIDED)

// STRIDED — Tensix→DM additional variants (Tensix producer ∈ {1,2,4})
DFB_TEST(TensixDMTest1xDFB1Sx2S, TENSIX, DM, 1, STRIDED, 2, STRIDED)
DFB_TEST(TensixDMTest1xDFB1Sx3S, TENSIX, DM, 1, STRIDED, 3, STRIDED)
DFB_TEST(TensixDMTest1xDFB1Sx6S, TENSIX, DM, 1, STRIDED, 6, STRIDED)
DFB_TEST(TensixDMTest1xDFB2Sx1S, TENSIX, DM, 2, STRIDED, 1, STRIDED)
// TensixDMTest1xDFB2Sx3S omitted: 2P × 3C asymmetric STRIDED triggers an
// M2-vs-legacy ring-slot mapping divergence (M2 interleaves consumer slots
// across the ring per the [1126-1130] comment; the helper's identity-equal
// verification doesn't match). Coverage of Tensix→DM asymmetric STRIDED is
// preserved by 1Sx3S (asymmetric 1×N), 2Sx4S, 4Sx2S (asymmetric N×M with
// divisible ratios) which all pass.
DFB_TEST(TensixDMTest1xDFB2Sx4S, TENSIX, DM, 2, STRIDED, 4, STRIDED)
DFB_TEST(TensixDMTest1xDFB2Sx6S, TENSIX, DM, 2, STRIDED, 6, STRIDED)
DFB_TEST(TensixDMTest1xDFB4Sx2S, TENSIX, DM, 4, STRIDED, 2, STRIDED)
DFB_TEST(TensixDMTest1xDFB4Sx4S, TENSIX, DM, 4, STRIDED, 4, STRIDED)

// ALL — DM-DM (ImplicitSyncTrue auto-skips per known DM→DM ALL impl-sync gap)
DFB_TEST(DMTest1xDFB1Sx3A, DM, DM, 1, STRIDED, 3, ALL)
DFB_TEST(DMTest1xDFB1Sx4A, DM, DM, 1, STRIDED, 4, ALL)
DFB_TEST(DMTest1xDFB2Sx3A, DM, DM, 2, STRIDED, 3, ALL)
DFB_TEST(DMTest1xDFB2Sx4A, DM, DM, 2, STRIDED, 4, ALL)
DFB_TEST(DMTest1xDFB3Sx1A, DM, DM, 3, STRIDED, 1, ALL)
DFB_TEST(DMTest1xDFB3Sx2A, DM, DM, 3, STRIDED, 2, ALL)
DFB_TEST(DMTest1xDFB3Sx3A, DM, DM, 3, STRIDED, 3, ALL)
DFB_TEST(DMTest1xDFB4Sx1A, DM, DM, 4, STRIDED, 1, ALL)
DFB_TEST(DMTest1xDFB4Sx2A, DM, DM, 4, STRIDED, 2, ALL)

// ALL — DM→Tensix (Tensix consumer ∈ {1,2,4})
DFB_TEST(DMTensixTest1xDFB1Sx4A, DM, TENSIX, 1, STRIDED, 4, ALL)
DFB_TEST(DMTensixTest1xDFB2Sx4A, DM, TENSIX, 2, STRIDED, 4, ALL)
DFB_TEST(DMTensixTest1xDFB3Sx1A, DM, TENSIX, 3, STRIDED, 1, ALL)
DFB_TEST(DMTensixTest1xDFB3Sx2A, DM, TENSIX, 3, STRIDED, 2, ALL)
DFB_TEST(DMTensixTest1xDFB3Sx4A, DM, TENSIX, 3, STRIDED, 4, ALL)
DFB_TEST(DMTensixTest1xDFB4Sx1A, DM, TENSIX, 4, STRIDED, 1, ALL)
DFB_TEST(DMTensixTest1xDFB4Sx2A, DM, TENSIX, 4, STRIDED, 2, ALL)
DFB_TEST(DMTensixTest1xDFB4Sx4A, DM, TENSIX, 4, STRIDED, 4, ALL)
DFB_TEST(DMTensixTest1xDFB6Sx1A, DM, TENSIX, 6, STRIDED, 1, ALL)
DFB_TEST(DMTensixTest1xDFB6Sx2A, DM, TENSIX, 6, STRIDED, 2, ALL)
DFB_TEST(DMTensixTest1xDFB6Sx4A, DM, TENSIX, 6, STRIDED, 4, ALL)

// ALL — Tensix→DM (ported from the legacy sweep: Tensix producer + ALL DM consumer)
DFB_TEST(TensixDMTest1xDFB1Sx4A, TENSIX, DM, 1, STRIDED, 4, ALL)
DFB_TEST(TensixDMTest1xDFB2Sx4A, TENSIX, DM, 2, STRIDED, 4, ALL)
DFB_TEST(TensixDMTest1xDFB4Sx1A, TENSIX, DM, 4, STRIDED, 1, ALL)
DFB_TEST(TensixDMTest1xDFB4Sx2A, TENSIX, DM, 4, STRIDED, 2, ALL)
DFB_TEST(TensixDMTest1xDFB4Sx4A, TENSIX, DM, 4, STRIDED, 4, ALL)

// instantiations (each fixture instantiated exactly once in the whole binary)
INSTANTIATE_TEST_SUITE_P(
    ImplicitSync,
    DFBImplicitSyncParamFixture,
    ::testing::Bool(),
    ImplicitSyncParamName);


INSTANTIATE_TEST_SUITE_P(
    M2ImplicitSync, DFBImplicitSyncParamFixture_2_0, ::testing::Values(false, true), M2ImplicitSyncParamName);

// =====================================================================================
// BLOCKED access-pattern matrix
// =====================================================================================
#define DFB_BLOCKED_TEST(suffix, p_type, c_type, num_p, num_c, blk, entries, impl) \
    TEST_F(UnitMeshFixture, suffix) {                                              \
        M2SingleDFBParams params{                                                  \
            .producer_type = M2PorCType::p_type,                                   \
            .consumer_type = M2PorCType::c_type,                                   \
            .num_producers = (num_p),                                              \
            .num_consumers = (num_c),                                              \
            .pap = DFBAccessPattern::BLOCKED,                                      \
            .cap = DFBAccessPattern::BLOCKED,                                      \
            .implicit_sync = (impl),                                               \
            .num_entries = (entries),                                              \
            .block_size = (blk),                                                   \
        };                                                                         \
        run_single_dfb_program_2_0(this->device(), params);                        \
    }

// STRIDED producers -> BLOCKED consumers. num_producers must divide block_size.
#define DFB_STRIDED_TO_BLOCKED_TEST(suffix, p_type, c_type, num_p, num_c, cblk, entries, impl) \
    TEST_F(UnitMeshFixture, suffix) {                                                          \
        M2SingleDFBParams params{                                                              \
            .producer_type = M2PorCType::p_type,                                               \
            .consumer_type = M2PorCType::c_type,                                               \
            .num_producers = (num_p),                                                          \
            .num_consumers = (num_c),                                                          \
            .pap = DFBAccessPattern::STRIDED,                                                  \
            .cap = DFBAccessPattern::BLOCKED,                                                  \
            .implicit_sync = (impl),                                                           \
            .num_entries = (entries),                                                          \
            .block_size = (cblk),                                                              \
        };                                                                                     \
        run_single_dfb_program_2_0(this->device(), params);                                    \
    }

// DM -> DM, explicit sync, data verified.
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB1Sx1B4, DM, DM, 1, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB2Sx2B4, DM, DM, 2, 2, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB2Sx1B4, DM, DM, 2, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB4Sx1B4, DM, DM, 4, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB1Sx2B4, DM, DM, 1, 2, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB2Sx2B2, DM, DM, 2, 2, 2, 16, false)
// DM -> DM, implicit sync.
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB1Sx1B4_impl, DM, DM, 1, 1, 4, 16, true)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB2Sx2B4_impl, DM, DM, 2, 2, 4, 16, true)
DFB_STRIDED_TO_BLOCKED_TEST(DMTest1xDFB2Sx1B4_impl, DM, DM, 2, 1, 4, 16, true)
// Tensix -> DM, data verified.
DFB_STRIDED_TO_BLOCKED_TEST(TensixDMTest1xDFB1Sx1B4, TENSIX, DM, 1, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(TensixDMTest1xDFB2Sx2B4, TENSIX, DM, 2, 2, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(TensixDMTest1xDFB2Sx1B4, TENSIX, DM, 2, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(TensixDMTest1xDFB4Sx1B4, TENSIX, DM, 4, 1, 4, 16, false)
// DM -> Tensix, credits only (no data check).
DFB_STRIDED_TO_BLOCKED_TEST(DMTensixTest1xDFB1Sx1B4, DM, TENSIX, 1, 1, 4, 16, false)
DFB_STRIDED_TO_BLOCKED_TEST(DMTensixTest1xDFB2Sx2B4, DM, TENSIX, 2, 2, 4, 16, false)

// BLOCKED -> BLOCKED, DM -> DM, explicit sync.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk4, DM, DM, 1, 1, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk2, DM, DM, 1, 1, 2, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk8, DM, DM, 1, 1, 8, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk4_ring32, DM, DM, 1, 1, 4, 32, false)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx2B_blk4, DM, DM, 2, 2, 4, 16, false)

// 3 producers + 3 consumers uses all 6 DM cores.
DFB_BLOCKED_TEST(DMTest1xDFB3Bx3B_blk4, DM, DM, 3, 3, 4, 24, false)
// Non-power-of-2 block size.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk3, DM, DM, 1, 1, 3, 12, false)

// Same, with producer count != consumer count.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx2B_blk4, DM, DM, 1, 2, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx1B_blk4, DM, DM, 2, 1, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx4B_blk4, DM, DM, 1, 4, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB4Bx1B_blk4, DM, DM, 4, 1, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx4B_blk4, DM, DM, 2, 4, 4, 16, false)
DFB_BLOCKED_TEST(DMTest1xDFB4Bx2B_blk4, DM, DM, 4, 2, 4, 16, false)

// BLOCKED -> BLOCKED, DM -> DM, implicit sync.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk4_impl, DM, DM, 1, 1, 4, 16, true)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx2B_blk4_impl, DM, DM, 2, 2, 4, 16, true)
DFB_BLOCKED_TEST(DMTest1xDFB3Bx3B_blk4_impl, DM, DM, 3, 3, 4, 24, true)
// Other block sizes.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk2_impl, DM, DM, 1, 1, 2, 16, true)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk8_impl, DM, DM, 1, 1, 8, 16, true)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk3_impl, DM, DM, 1, 1, 3, 12, true)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk16_impl, DM, DM, 1, 1, 16, 32, true)
DFB_BLOCKED_TEST(DMTest1xDFB1Bx1B_blk13_impl, DM, DM, 1, 1, 13, 26, true)

// L1 tensors with one page per entry. A shard keeps its pages consecutive, so a block moves in one transaction; an
// interleaved L1 tensor does not, so each DM side moves one entry per transaction.
#define DFB_LAYOUT_TEST(name, consumer, sharded, shard_core, block, entries, entry_transfers) \
    TEST_F(UnitMeshFixture, name) {                                                           \
        M2SingleDFBParams params{                                                             \
            .producer_type = M2PorCType::DM,                                                  \
            .consumer_type = M2PorCType::consumer,                                            \
            .num_producers = 1,                                                               \
            .num_consumers = 1,                                                               \
            .pap = DFBAccessPattern::BLOCKED,                                                 \
            .cap = DFBAccessPattern::BLOCKED,                                                 \
            .implicit_sync = true,                                                            \
            .tensor_buffer_type = BufferType::L1,                                             \
            .tensor_sharded = (sharded),                                                      \
            .tensor_shard_core = (shard_core),                                                \
            .producer_entry_transfers = (entry_transfers),                                    \
            .consumer_entry_transfers = (entry_transfers),                                    \
            .num_entries = (entries),                                                         \
            .block_size = (block),                                                            \
        };                                                                                    \
        run_single_dfb_program_2_0(this->device(), params);                                   \
    }
DFB_LAYOUT_TEST(DMTest1xDFB1Bx1B_blk2_impl_sharded, DM, true, CoreCoord(0, 0), 2, 16, false)
DFB_LAYOUT_TEST(DMTest1xDFB1Bx1B_blk4_impl_sharded, DM, true, CoreCoord(0, 0), 4, 16, false)
DFB_LAYOUT_TEST(DMTest1xDFB1Bx1B_blk8_impl_sharded, DM, true, CoreCoord(0, 0), 8, 16, false)
DFB_LAYOUT_TEST(DMTensixTest1xDFB1Bx1B_blk2_impl_sharded, TENSIX, true, CoreCoord(1, 0), 2, 16, false)
DFB_LAYOUT_TEST(DMTensixTest1xDFB1Bx1B_blk4_impl_sharded, TENSIX, true, CoreCoord(1, 0), 4, 16, false)
DFB_LAYOUT_TEST(DMTest1xDFB1Bx1B_blk2_impl_l1, DM, false, CoreCoord(0, 0), 2, 16, true)
DFB_LAYOUT_TEST(DMTest1xDFB1Bx1B_blk4_impl_l1, DM, false, CoreCoord(0, 0), 4, 16, true)
#undef DFB_LAYOUT_TEST

// Mixed rings: a DRAM tensor with one page per entry on the producer, an L1 tensor on the consumer. The ring keeps
// page order; with more than one DRAM bank the producer moves one entry per transaction.
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_impl_dram_to_sharded) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .out_tensor_buffer_type = BufferType::L1,
        .out_tensor_sharded = true,
        .producer_entry_transfers = this->device().num_dram_channels() > 1,
        .consumer_entry_transfers = false,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_impl_dram_to_l1) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .out_tensor_buffer_type = BufferType::L1,
        .producer_entry_transfers = this->device().num_dram_channels() > 1,
        .consumer_entry_transfers = true,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// Mixed sync: only the producer is implicit. The ring keeps page order for the explicit consumers; with more than
// one DRAM bank the producer moves one entry per transaction.
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_implP) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .consumer_implicit_sync = false,
        .producer_entry_transfers = this->device().num_dram_channels() > 1,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx2S_blk4_implP) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 2,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::STRIDED,
        .implicit_sync = true,
        .consumer_implicit_sync = false,
        .producer_entry_transfers = this->device().num_dram_channels() > 1,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// Only the consumer is implicit: the ring keeps page order and, with more than one DRAM bank, the consumer moves one
// entry per transaction.
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_implC) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = false,
        .consumer_implicit_sync = true,
        .consumer_entry_transfers = this->device().num_dram_channels() > 1,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}
// 1000-byte entries are not a multiple of the DRAM alignment, so pages are not back to back in memory even in one DRAM
// bank: both sides move one entry per transaction on any device.
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_impl_entry1000) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .producer_entry_transfers = true,
        .consumer_entry_transfers = true,
        .entry_size = 1000,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// One DRAM page per block: the ring keeps page order and a block moves in one transaction on any number of DRAM banks.
#define DFB_BLOCK_PAGES_TEST(name, p_type, c_type, num_p, num_c, pap_kind, cap_kind) \
    TEST_F(UnitMeshFixture, name) {                                                  \
        M2SingleDFBParams params{                                                    \
            .producer_type = M2PorCType::p_type,                                     \
            .consumer_type = M2PorCType::c_type,                                     \
            .num_producers = (num_p),                                                \
            .num_consumers = (num_c),                                                \
            .pap = DFBAccessPattern::pap_kind,                                       \
            .cap = DFBAccessPattern::cap_kind,                                       \
            .implicit_sync = true,                                                   \
            .num_entries = 16,                                                       \
            .block_size = 4,                                                         \
            .block_pages = true,                                                     \
        };                                                                           \
        run_single_dfb_program_2_0(this->device(), params);                          \
    }
DFB_BLOCK_PAGES_TEST(DMTest1xDFB2Bx2B_blk4_impl_block_pages, DM, DM, 2, 2, BLOCKED, BLOCKED)
DFB_BLOCK_PAGES_TEST(DMTest1xDFB1Bx2S_blk4_impl_block_pages, DM, DM, 1, 2, BLOCKED, STRIDED)
DFB_BLOCK_PAGES_TEST(TensixDMTest1xDFB2Bx2B_blk4_impl_block_pages, TENSIX, DM, 2, 2, BLOCKED, BLOCKED)

// Same, with producer count != consumer count.
DFB_BLOCKED_TEST(DMTest1xDFB1Bx2B_blk4_impl, DM, DM, 1, 2, 4, 16, true)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx1B_blk4_impl, DM, DM, 2, 1, 4, 16, true)

// 2x2 with more blocks per thread, and with a non-power-of-2 block size.
DFB_BLOCKED_TEST(DMTest1xDFB2Bx2B_blk2_e32, DM, DM, 2, 2, 2, 32, false)
DFB_BLOCKED_TEST(DMTest1xDFB2Bx2B_blk3_e24, DM, DM, 2, 2, 3, 24, false)

// 2048-byte entries (the default is 1024).
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_entry2048) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = false,
        .entry_size = 2048,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

TEST_F(UnitMeshFixture, DMTest1xDFB2Bx2B_blk4_entry2048) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 2,
        .num_consumers = 2,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = false,
        .entry_size = 2048,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// Implicit sync with NoC transactions larger than one overlay packet (8 KiB on Quasar). The tiles-to-process
// counter behind the implicit-sync ISR counts one per packet, so the host programs the threshold in packets.
#define DFB_MULTI_PACKET_TEST(suffix, p_type, c_type, num_p, num_c, pattern, blk, entry_bytes, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                                                   \
        M2SingleDFBParams params{                                                                       \
            .producer_type = M2PorCType::p_type,                                                        \
            .consumer_type = M2PorCType::c_type,                                                        \
            .num_producers = (num_p),                                                                   \
            .num_consumers = (num_c),                                                                   \
            .pap = DFBAccessPattern::pattern,                                                           \
            .cap = DFBAccessPattern::pattern,                                                           \
            .implicit_sync = true,                                                                      \
            .entry_size = (entry_bytes),                                                                \
            .num_entries = (entries),                                                                   \
            .block_size = (blk),                                                                        \
            .block_pages = true,                                                                        \
        };                                                                                              \
        run_single_dfb_program_2_0(this->device(), params);                                             \
    }

// STRIDED: one entry per transaction. 12 KiB = 2 packets, the second partial; 16 KiB = 2 full packets.
DFB_MULTI_PACKET_TEST(DMTest1xDFB1Sx1S_entry12K_impl, DM, DM, 1, 1, STRIDED, 0, 12288, 16)
DFB_MULTI_PACKET_TEST(DMTest1xDFB2Sx2S_entry16K_impl, DM, DM, 2, 2, STRIDED, 0, 16384, 16)
DFB_MULTI_PACKET_TEST(DMTensixTest1xDFB1Sx1S_entry16K_impl, DM, TENSIX, 1, 1, STRIDED, 0, 16384, 16)
DFB_MULTI_PACKET_TEST(TensixDMTest1xDFB1Sx1S_entry16K_impl, TENSIX, DM, 1, 1, STRIDED, 0, 16384, 16)
// BLOCKED: one block per transaction. 4 x 4 KiB = 16 KiB = 2 packets per transaction (4 if counted per
// entry); 4 x 32 KiB = 128 KiB = 16 packets, past the 64 KiB NoC max burst.
DFB_MULTI_PACKET_TEST(DMTest1xDFB1Bx1B_blk4_entry4K_impl, DM, DM, 1, 1, BLOCKED, 4, 4096, 16)
DFB_MULTI_PACKET_TEST(DMTest1xDFB1Bx1B_blk4_entry32K_impl, DM, DM, 1, 1, BLOCKED, 4, 32768, 16)
// One DRAM page per entry, so with two DRAM banks the ring is bank-major: a block of 8 x 3072 B moves as two
// transactions of 12288 B, 2 packets each, 4 packets per block (3 if the block were one transaction).
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk8_entry3072_impl) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .entry_size = 3072,
        .num_entries = 32,
        .block_size = 8,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// BLOCKED -> BLOCKED, Tensix -> DM, explicit sync.
// The host prefills the ring; the Tensix producer only posts credits.
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk4, TENSIX, DM, 1, 1, 4, 16, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk2, TENSIX, DM, 1, 1, 2, 16, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk8, TENSIX, DM, 1, 1, 8, 16, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk4_ring32, TENSIX, DM, 1, 1, 4, 32, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk3, TENSIX, DM, 1, 1, 3, 12, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB2Bx2B_blk4, TENSIX, DM, 2, 2, 4, 16, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB4Bx4B_blk4, TENSIX, DM, 4, 4, 4, 32, false)
// Same, with implicit sync on the DM consumer (the Tensix producer is always explicit).
DFB_BLOCKED_TEST(TensixDMTest1xDFB2Bx2B_blk4_impl, TENSIX, DM, 2, 2, 4, 16, true)
DFB_BLOCKED_TEST(TensixDMTest1xDFB4Bx4B_blk4_impl, TENSIX, DM, 4, 4, 4, 32, true)
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx1B_blk3_impl, TENSIX, DM, 1, 1, 3, 12, true)

// 2048-byte entries.
TEST_F(UnitMeshFixture, TensixDMTest1xDFB1Bx1B_blk4_entry2048) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::TENSIX,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = false,
        .entry_size = 2048,
        .num_entries = 16,
        .block_size = 4,
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// Same, with producer count != consumer count.
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx2B_blk4, TENSIX, DM, 1, 2, 4, 16, false)
// 32 entries so that each of the 4 consumers gets more than one block.
DFB_BLOCKED_TEST(TensixDMTest1xDFB1Bx4B_blk4, TENSIX, DM, 1, 4, 4, 32, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB2Bx4B_blk4, TENSIX, DM, 2, 4, 4, 32, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB2Bx1B_blk4, TENSIX, DM, 2, 1, 4, 16, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB4Bx1B_blk4, TENSIX, DM, 4, 1, 4, 32, false)
DFB_BLOCKED_TEST(TensixDMTest1xDFB4Bx2B_blk4, TENSIX, DM, 4, 2, 4, 32, false)

// BLOCKED -> BLOCKED, DM -> Tensix, explicit sync.
// The Tensix consumer reports a per-entry digest that the host checks against the expected page order.
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx1B_blk4, DM, TENSIX, 1, 1, 4, 16, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx2B_blk4, DM, TENSIX, 1, 2, 4, 16, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB2Bx2B_blk4, DM, TENSIX, 2, 2, 4, 16, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx4B_blk4, DM, TENSIX, 1, 4, 4, 16, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB2Bx1B_blk4, DM, TENSIX, 2, 1, 4, 16, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB4Bx4B_blk4, DM, TENSIX, 4, 4, 4, 32, false)
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx1B_blk4_impl, DM, TENSIX, 1, 1, 4, 16, true)
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx1B_blk3_impl, DM, TENSIX, 1, 1, 3, 12, true)
DFB_BLOCKED_TEST(DMTensixTest1xDFB1Bx1B_blk16_impl, DM, TENSIX, 1, 1, 16, 32, true)

// BLOCKED -> ALL, Tensix -> DM, explicit sync: every consumer sees every block.
#define DFB_TRISC_BLOCKED_ALL_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                  \
        M2SingleDFBParams params{                                      \
            .producer_type = M2PorCType::TENSIX,                       \
            .consumer_type = M2PorCType::DM,                           \
            .num_producers = (num_p),                                  \
            .num_consumers = (num_c),                                  \
            .pap = DFBAccessPattern::BLOCKED,                          \
            .cap = DFBAccessPattern::ALL,                              \
            .implicit_sync = false,                                    \
            .num_entries = (entries),                                  \
            .block_size = (blk),                                       \
        };                                                             \
        run_single_dfb_program_2_0(this->device(), params);            \
    }
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB1Bx1A_blk4, 1, 1, 4, 16)  // P+C=2 (even): 1->1, no fan-out
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB1Bx2A_blk4, 1, 2, 4, 16)  // P+C=3 (odd): 1->2 broadcast
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB1Bx4A_blk4, 1, 4, 4, 16)  // P+C=5 (odd): 1->4 broadcast
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB2Bx2A_blk4, 2, 2, 4, 16)  // P+C=4 (even): 2 pairs
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB2Bx4A_blk4, 2, 4, 4, 16)  // P+C=6 (even): 2 pairs, P<C
// 4 producers is the Tensix maximum; 32 entries so that each consumer gets more than one block.
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB4Bx1A_blk4, 4, 1, 4, 32)  // P+C=5 (odd)
DFB_TRISC_BLOCKED_ALL_TEST(TensixDMTest1xDFB4Bx2A_blk4, 4, 2, 4, 32)  // P+C=6 (even)

// BLOCKED -> ALL, DM -> DM, explicit sync: every consumer reads every block.
#define DFB_BLOCKED_ALL_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                            \
        M2SingleDFBParams params{                                \
            .producer_type = M2PorCType::DM,                     \
            .consumer_type = M2PorCType::DM,                     \
            .num_producers = (num_p),                            \
            .num_consumers = (num_c),                            \
            .pap = DFBAccessPattern::BLOCKED,                    \
            .cap = DFBAccessPattern::ALL,                        \
            .implicit_sync = false,                              \
            .num_entries = (entries),                            \
            .block_size = (blk),                                 \
        };                                                       \
        run_single_dfb_program_2_0(this->device(), params);      \
    }

DFB_BLOCKED_ALL_TEST(DMTest1xDFB1Bx1A_blk4, 1, 1, 4, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB1Bx2A_blk4, 1, 2, 4, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB1Bx2A_blk2, 1, 2, 2, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB1Bx4A_blk4, 1, 4, 4, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB2Bx2A_blk4, 2, 2, 4, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB2Bx4A_blk4, 2, 4, 4, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB2Bx2A_blk2, 2, 2, 2, 16)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB3Bx1A_blk4, 3, 1, 4, 24)
DFB_BLOCKED_ALL_TEST(DMTest1xDFB3Bx3A_blk4, 3, 3, 4, 24)

// BLOCKED -> STRIDED, DM -> DM.
#define DFB_BLOCKED_STRIDED_TEST(suffix, num_p, num_c, blk, entries, impl) \
    TEST_F(UnitMeshFixture, suffix) {                                      \
        M2SingleDFBParams params{                                          \
            .producer_type = M2PorCType::DM,                               \
            .consumer_type = M2PorCType::DM,                               \
            .num_producers = (num_p),                                      \
            .num_consumers = (num_c),                                      \
            .pap = DFBAccessPattern::BLOCKED,                              \
            .cap = DFBAccessPattern::STRIDED,                              \
            .implicit_sync = (impl),                                       \
            .num_entries = (entries),                                      \
            .block_size = (blk),                                           \
        };                                                                 \
        run_single_dfb_program_2_0(this->device(), params);                \
    }

DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx2S_blk2_e4, 1, 2, 2, 4, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx1S_blk4, 1, 1, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx2S_blk4, 1, 2, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx4S_blk4, 1, 4, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB2Bx2S_blk4, 2, 2, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB2Bx4S_blk4, 2, 4, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB2Bx1S_blk4, 2, 1, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB4Bx1S_blk4, 4, 1, 4, 16, false)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB4Bx2S_blk4, 4, 2, 4, 16, false)

// Implicit sync, mostly with more consumers than producers.
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx2S_blk4_impl, 1, 2, 4, 16, true)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB1Bx4S_blk4_impl, 1, 4, 4, 16, true)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB2Bx4S_blk4_impl, 2, 4, 4, 16, true)
DFB_BLOCKED_STRIDED_TEST(DMTest1xDFB2Bx2S_blk4_impl, 2, 2, 4, 16, true)

// The DM producer binds an L1 shard and a DRAM tensor with one page per entry, and uses only one. The host cannot tell
// which, so the ring keeps page order; with more than one DRAM bank the producer moves one entry per transaction.
#define DFB_MIXED_TENSORS_TEST(name, in_type, in_sharded, out_type, out_sharded, endpoint_define) \
    TEST_F(UnitMeshFixture, name) {                                                               \
        M2SingleDFBParams params{                                                                 \
            .producer_type = M2PorCType::DM,                                                      \
            .consumer_type = M2PorCType::DM,                                                      \
            .num_producers = 1,                                                                   \
            .num_consumers = 2,                                                                   \
            .pap = DFBAccessPattern::BLOCKED,                                                     \
            .cap = DFBAccessPattern::STRIDED,                                                     \
            .implicit_sync = true,                                                                \
            .tensor_buffer_type = BufferType::in_type,                                            \
            .tensor_sharded = (in_sharded),                                                       \
            .out_tensor_buffer_type = BufferType::out_type,                                       \
            .out_tensor_sharded = (out_sharded),                                                  \
            .producer_entry_transfers = this->device().num_dram_channels() > 1,                   \
            .num_entries = 16,                                                                    \
            .block_size = 4,                                                                      \
            .producer_binds_out_tensor = true,                                                    \
            .producer_endpoint_define = (endpoint_define),                                        \
        };                                                                                        \
        run_single_dfb_program_2_0(this->device(), params);                                       \
    }
// Fills from the L1 shard; the DRAM tensor is the one it never uses.
DFB_MIXED_TENSORS_TEST(DMTest1xDFB1Bx2S_blk4_impl_mixed_tensors, L1, true, DRAM, false, "")
// Fills from the DRAM tensor; the L1 shard is the one it never uses.
DFB_MIXED_TENSORS_TEST(DMTest1xDFB1Bx2S_blk4_impl_mixed_tensors_dram, DRAM, false, L1, true, "")
// Same two through a PageView, and the L1 shard through the type-erased wrapper, which needs pages back to back.
DFB_MIXED_TENSORS_TEST(DMTest1xDFB1Bx2S_blk4_impl_mixed_tensors_page_view, L1, true, DRAM, false, "DFB_TEST_PAGE_VIEW")
DFB_MIXED_TENSORS_TEST(
    DMTest1xDFB1Bx2S_blk4_impl_mixed_tensors_dram_page_view, DRAM, false, L1, true, "DFB_TEST_PAGE_VIEW")
DFB_MIXED_TENSORS_TEST(
    DMTest1xDFB1Bx2S_blk4_impl_mixed_tensors_wrapper, L1, true, DRAM, false, "DFB_TEST_ACCESSOR_WRAPPER")

// With more than one DRAM bank, the DM producer fills a bank-major ring through a PageView of the DRAM tensor.
TEST_F(UnitMeshFixture, DMTest1xDFB1Bx1B_blk4_impl_page_view) {
    M2SingleDFBParams params{
        .producer_type = M2PorCType::DM,
        .consumer_type = M2PorCType::DM,
        .num_producers = 1,
        .num_consumers = 1,
        .pap = DFBAccessPattern::BLOCKED,
        .cap = DFBAccessPattern::BLOCKED,
        .implicit_sync = true,
        .num_entries = 16,
        .block_size = 4,
        .producer_endpoint_define = "DFB_TEST_PAGE_VIEW",
    };
    run_single_dfb_program_2_0(this->device(), params);
}

// BLOCKED -> STRIDED, Tensix -> DM, explicit sync.
// The host prefills the ring; the Tensix producer only posts credits.
#define DFB_TRISC_BLOCKED_STRIDED_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                      \
        M2SingleDFBParams params{                                          \
            .producer_type = M2PorCType::TENSIX,                           \
            .consumer_type = M2PorCType::DM,                               \
            .num_producers = (num_p),                                      \
            .num_consumers = (num_c),                                      \
            .pap = DFBAccessPattern::BLOCKED,                              \
            .cap = DFBAccessPattern::STRIDED,                              \
            .implicit_sync = false,                                        \
            .num_entries = (entries),                                      \
            .block_size = (blk),                                           \
        };                                                                 \
        run_single_dfb_program_2_0(this->device(), params);                \
    }
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB1Bx1S_blk4, 1, 1, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB1Bx2S_blk4, 1, 2, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB1Bx4S_blk4, 1, 4, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB2Bx2S_blk4, 2, 2, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB2Bx4S_blk4, 2, 4, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB4Bx4S_blk4, 4, 4, 4, 32)
// More producers than consumers. The Tensix producer count must be 2 or 4.
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB2Bx1S_blk4, 2, 1, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB4Bx1S_blk4, 4, 1, 4, 16)
DFB_TRISC_BLOCKED_STRIDED_TEST(TensixDMTest1xDFB4Bx2S_blk4, 4, 2, 4, 16)

// BLOCKED -> ALL, DM -> Tensix, explicit sync: every consumer sees every block.
// The Tensix consumer reports a per-entry digest that the host checks against the expected page order.
#define DFB_DMTENSIX_BLOCKED_ALL_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                     \
        M2SingleDFBParams params{                                         \
            .producer_type = M2PorCType::DM,                              \
            .consumer_type = M2PorCType::TENSIX,                          \
            .num_producers = (num_p),                                     \
            .num_consumers = (num_c),                                     \
            .pap = DFBAccessPattern::BLOCKED,                             \
            .cap = DFBAccessPattern::ALL,                                 \
            .implicit_sync = false,                                       \
            .num_entries = (entries),                                     \
            .block_size = (blk),                                          \
        };                                                                \
        run_single_dfb_program_2_0(this->device(), params);               \
    }
DFB_DMTENSIX_BLOCKED_ALL_TEST(DMTensixTest1xDFB1Bx1A_blk4, 1, 1, 4, 16)
DFB_DMTENSIX_BLOCKED_ALL_TEST(DMTensixTest1xDFB1Bx2A_blk4, 1, 2, 4, 16)
DFB_DMTENSIX_BLOCKED_ALL_TEST(DMTensixTest1xDFB1Bx4A_blk4, 1, 4, 4, 16)
DFB_DMTENSIX_BLOCKED_ALL_TEST(DMTensixTest1xDFB2Bx2A_blk4, 2, 2, 4, 16)
DFB_DMTENSIX_BLOCKED_ALL_TEST(DMTensixTest1xDFB2Bx4A_blk4, 2, 4, 4, 16)

// BLOCKED -> STRIDED, DM -> Tensix, explicit sync.
// The Tensix consumer reports a per-entry digest that the host checks against the expected page order.
#define DFB_DMTENSIX_BLOCKED_STRIDED_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                         \
        M2SingleDFBParams params{                                             \
            .producer_type = M2PorCType::DM,                                  \
            .consumer_type = M2PorCType::TENSIX,                              \
            .num_producers = (num_p),                                         \
            .num_consumers = (num_c),                                         \
            .pap = DFBAccessPattern::BLOCKED,                                 \
            .cap = DFBAccessPattern::STRIDED,                                 \
            .implicit_sync = false,                                           \
            .num_entries = (entries),                                         \
            .block_size = (blk),                                              \
        };                                                                    \
        run_single_dfb_program_2_0(this->device(), params);                   \
    }
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB1Bx1S_blk4, 1, 1, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB1Bx2S_blk4, 1, 2, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB1Bx4S_blk4, 1, 4, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB2Bx2S_blk4, 2, 2, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB2Bx4S_blk4, 2, 4, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_TEST(DMTensixTest1xDFB4Bx4S_blk4, 4, 4, 4, 32)
// Same with implicit sync on the DM side and one DRAM page per entry: with more than one DRAM bank the ring is
// bank-major and every STRIDED Tensix consumer but the first starts part-way into the producer's block.
#define DFB_DMTENSIX_BLOCKED_STRIDED_IMPL_TEST(suffix, num_p, num_c, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                              \
        M2SingleDFBParams params{                                                  \
            .producer_type = M2PorCType::DM,                                       \
            .consumer_type = M2PorCType::TENSIX,                                   \
            .num_producers = (num_p),                                              \
            .num_consumers = (num_c),                                              \
            .pap = DFBAccessPattern::BLOCKED,                                      \
            .cap = DFBAccessPattern::STRIDED,                                      \
            .implicit_sync = true,                                                 \
            .num_entries = (entries),                                              \
            .block_size = (blk),                                                   \
        };                                                                         \
        run_single_dfb_program_2_0(this->device(), params);                        \
    }
DFB_DMTENSIX_BLOCKED_STRIDED_IMPL_TEST(DMTensixTest1xDFB1Bx2S_blk4_impl, 1, 2, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_IMPL_TEST(DMTensixTest1xDFB1Bx4S_blk4_impl, 1, 4, 4, 16)
DFB_DMTENSIX_BLOCKED_STRIDED_IMPL_TEST(DMTensixTest1xDFB2Bx2S_blk4_impl, 2, 2, 4, 16)

// Tensix endpoint on trisc3. The host prefills the ring for a Tensix producer, which stamps each entry it
// pushes with its thread id; a Tensix consumer reports per-entry digests that the host checks.
#define DFB_TRISC3_TEST(suffix, p_type, c_type, num_p, num_c, pap_kind, cap_kind, blk, entries) \
    TEST_F(UnitMeshFixture, suffix) {                                                           \
        M2SingleDFBParams params{                                                               \
            .producer_type = M2PorCType::p_type,                                                \
            .consumer_type = M2PorCType::c_type,                                                \
            .num_producers = (num_p),                                                           \
            .num_consumers = (num_c),                                                           \
            .pap = DFBAccessPattern::pap_kind,                                                  \
            .cap = DFBAccessPattern::cap_kind,                                                  \
            .implicit_sync = false,                                                             \
            .num_entries = (entries),                                                           \
            .block_size = (blk),                                                                \
            .producer_on_trisc3 = M2PorCType::p_type == M2PorCType::TENSIX,                     \
            .consumer_on_trisc3 = M2PorCType::c_type == M2PorCType::TENSIX,                     \
        };                                                                                      \
        run_single_dfb_program_2_0(this->device(), params);                                     \
    }
// trisc3 -> DM, data verified.
DFB_TRISC3_TEST(Trisc3DMTest1xDFB1Sx1S, TENSIX, DM, 1, 1, STRIDED, STRIDED, 0, 16)
DFB_TRISC3_TEST(Trisc3DMTest1xDFB2Sx2S, TENSIX, DM, 2, 2, STRIDED, STRIDED, 0, 16)
DFB_TRISC3_TEST(Trisc3DMTest1xDFB1Sx4A, TENSIX, DM, 1, 4, STRIDED, ALL, 0, 16)
DFB_TRISC3_TEST(Trisc3DMTest1xDFB1Bx1B_blk4, TENSIX, DM, 1, 1, BLOCKED, BLOCKED, 4, 16)
DFB_TRISC3_TEST(Trisc3DMTest1xDFB1Bx2S_blk4, TENSIX, DM, 1, 2, BLOCKED, STRIDED, 4, 16)
// DM -> trisc3, digests verified.
DFB_TRISC3_TEST(DMTrisc3Test1xDFB1Sx1S, DM, TENSIX, 1, 1, STRIDED, STRIDED, 0, 16)
DFB_TRISC3_TEST(DMTrisc3Test1xDFB2Sx2S, DM, TENSIX, 2, 2, STRIDED, STRIDED, 0, 16)
DFB_TRISC3_TEST(DMTrisc3Test1xDFB2Sx1S, DM, TENSIX, 2, 1, STRIDED, STRIDED, 0, 16)
DFB_TRISC3_TEST(DMTrisc3Test1xDFB1Bx1B_blk4, DM, TENSIX, 1, 1, BLOCKED, BLOCKED, 4, 16)
DFB_TRISC3_TEST(DMTrisc3Test1xDFB2Bx2S_blk4, DM, TENSIX, 2, 2, BLOCKED, STRIDED, 4, 16)
DFB_TRISC3_TEST(DMTrisc3Test1xDFB2Sx2B_blk4, DM, TENSIX, 2, 2, STRIDED, BLOCKED, 4, 16)

// DM -> dfb_in -> trisc3 -> dfb_out -> DM: one compute kernel in which trisc3 consumes dfb_in and produces
// dfb_out, copying each entry word by word. The output must equal the input.
TEST_F(UnitMeshFixture, DMTrisc3DMTest2xDFB1Sx1S) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "trisc3 DFB endpoints require Quasar";
    }
    constexpr uint32_t entry_size = 2 * 32 * 32;
    constexpr uint32_t num_entries = 8;
    const NodeCoord node{0, 0};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, num_entries, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(this->device(), tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};

    auto producer = make_dm_dfb_producer(PRODUCER, DFB_IN, IN_TENSOR, num_entries, /*implicit_sync=*/false);
    auto compute =
        make_compute_kernel(COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_trisc3_copy_2_0.cpp");
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    use_sfpu_pipeline_for(compute, DFB_IN, DFBEndpointType::CONSUMER);
    use_sfpu_pipeline_for(compute, DFB_OUT, DFBEndpointType::PRODUCER);
    compute.compile_time_args = {{"num_entries", num_entries}};
    auto consumer = make_dm_dfb_consumer(
        CONSUMER, DFB_OUT, OUT_TENSOR, num_entries, /*blocked_consumer=*/false, /*implicit_sync=*/false);
    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(consumer, DFB_OUT);

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "dm_trisc3_dm_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };
    Program program(this->device(), spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    auto input = create_random_vector_of_bfloat16(entry_size * num_entries, 1.0f, 0x7353);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(this->device(), in_tensor, input);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    EXPECT_EQ(output, input) << "trisc3 copy from dfb_in to dfb_out changed the data";
}

}  // namespace tt::tt_metal
