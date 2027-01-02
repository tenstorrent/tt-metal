// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Quasar bring-up ladder. Every test is registered here, in ladder order, because gtest runs tests in
// source order within one file. Each test skips before any cluster opens unless TT_METAL_SIMULATOR names
// a Quasar simulator on the allowlist.

#include <gtest/gtest.h>

#include <string>

#include "harness/bringup_env.hpp"
#include "layers.hpp"

namespace quasar_bringup {
namespace {

class QuasarBringup : public ::testing::Test {
protected:
    void SetUp() override {
        const SimTarget& target = sim_target();
        if (!target.skip.empty()) {
            GTEST_SKIP() << target.skip;
        }
        const std::string why = scope_skip(::testing::UnitTest::GetInstance()->current_test_info()->name());
        if (!why.empty()) {
            GTEST_SKIP() << why;
        }
        h_ = &Harness::get();
    }

    Harness& h() { return *h_; }

private:
    Harness* h_ = nullptr;
};

// One TEST_F per DM, in source order, so each can be filtered alone (TEST_P would break the ladder order).
#define QB_DM_TEST(test, function, dm) \
    TEST_F(QuasarBringup, test##_DM##dm) { function(h(), dm); }

// One TEST_F per TRISC k = 4 * engine + TRISC, as for the DMs.
#define QB_K_TEST(test, function, k) \
    TEST_F(QuasarBringup, test##_K##k) { function(h(), k); }

TEST_F(QuasarBringup, L1_1_OpenAndHold) { l1_1_open_and_hold(h()); }

TEST_F(QuasarBringup, L1_2_FirstWord) { l1_2_first_word(h()); }

// qsr.s1 only: the scope table skips it on the back-ends with no SMU read path. It keeps its ladder place because
// its two reads decode at the pinned grendel commit.
TEST_F(QuasarBringup, L1_3_SmuRead) { l1_3_smu_read(h()); }

TEST_F(QuasarBringup, L2_1_NodeIdMap) { l2_1_node_id_map(h()); }

TEST_F(QuasarBringup, L2_2_WriteAllReadAll) { l2_2_write_all_read_all(h()); }

TEST_F(QuasarBringup, L2_4_WalkingAddress) { l2_4_walking_address(h()); }

TEST_F(QuasarBringup, L2_5_DramProbe) { l2_5_dram_probe(h()); }

TEST_F(QuasarBringup, L2_6a_LoadDmStubOneNode) { l2_6a_load_dm_stub_one_node(h()); }

TEST_F(QuasarBringup, L2_6_LoadAndCheck) { l2_6_load_and_check(h()); }

TEST_F(QuasarBringup, L3_0_CanaryDm0) { l3_0_canary_dm0(h()); }

// After L3_0: L2_3 runs DM stores, so it needs the DM start that L3_0 proves.
TEST_F(QuasarBringup, L2_3_PartialWords) { l2_3_partial_words(h()); }

QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 0)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 1)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 2)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 3)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 4)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 5)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 6)
QB_DM_TEST(L3_1_StartOneDm, l3_1_start_one_dm, 7)

QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 0)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 1)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 2)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 3)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 4)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 5)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 6)
QB_DM_TEST(L3_2_HoldAndRestart, l3_2_hold_and_restart, 7)

TEST_F(QuasarBringup, L3_3_AllDmsTogether) { l3_3_all_dms_together(h()); }

TEST_F(QuasarBringup, L4_0_Guard) { l4_0_guard(h()); }

QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 0)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 1)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 2)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 3)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 4)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 5)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 6)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 7)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 8)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 9)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 10)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 11)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 12)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 13)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 14)
QB_K_TEST(L4_1_OneTrisc_Default, l4_1_one_trisc_default, 15)

QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 0)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 1)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 2)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 3)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 4)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 5)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 6)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 7)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 8)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 9)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 10)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 11)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 12)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 13)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 14)
QB_K_TEST(L4_1_OneTrisc_Override, l4_1_one_trisc_override, 15)

TEST_F(QuasarBringup, L4_3_AllTriscs) { l4_3_all_triscs(h()); }

TEST_F(QuasarBringup, L5_1_FullNode) { l5_1_full_node(h()); }
TEST_F(QuasarBringup, L5_2_EveryNode) { l5_2_every_node(h()); }
TEST_F(QuasarBringup, L5_3_CoreSeesOwnNode) { l5_3_core_sees_own_node(h()); }
TEST_F(QuasarBringup, L5_4_L1Atomics) { l5_4_l1_atomics(h()); }
TEST_F(QuasarBringup, L5_5_PortConsistency) { l5_5_port_consistency(h()); }
TEST_F(QuasarBringup, L5_6_DmStartsTriscs) { l5_6_dm_starts_triscs(h()); }

QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 0)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 1)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 2)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 3)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 4)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 5)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 6)
QB_DM_TEST(L5_7_RoccSmoke, l5_7_rocc_smoke, 7)

TEST_F(QuasarBringup, L5_8_ClockGating) { l5_8_clock_gating(h()); }

TEST_F(QuasarBringup, L6_1_Self) { l6_1_self(h()); }
TEST_F(QuasarBringup, L6_2_Neighbour) { l6_2_neighbour(h()); }
TEST_F(QuasarBringup, L6_3_Dram) { l6_3_dram(h()); }
TEST_F(QuasarBringup, L6_4_De) { l6_4_de(h()); }
TEST_F(QuasarBringup, L6_5_Matrix) { l6_5_matrix(h()); }
TEST_F(QuasarBringup, L6_6_Multicast2x1) { l6_6_multicast_2x1(h()); }
TEST_F(QuasarBringup, L6_7_NocAtomic) { l6_7_noc_atomic(h()); }

TEST_F(QuasarBringup, L10_1_DeStub) { l10_1_de_stub(h()); }

// qsr.s1 only: the scope table skips it on the back-ends that run with the NOC ATT off. After L10_1: on a failed ping
// it reads two ATT registers from the host, and a read that does not decode ends a qsr.s1 session.
TEST_F(QuasarBringup, L6_8_AttAddressing) { l6_8_att_addressing(h()); }

// Opt-in and last in the binary: an access past the DRAM backing may end an emulator session.
TEST_F(QuasarBringup, L2_5b_DramPastBacking) { l2_5b_dram_past_backing(h()); }

}  // namespace
}  // namespace quasar_bringup
