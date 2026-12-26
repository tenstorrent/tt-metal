// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "harness/bringup_env.hpp"

// One function per bring-up test; test_quasar_bringup.cpp registers them in ladder order.
namespace quasar_bringup {

void l1_1_open_and_hold(Harness& h);
void l1_2_first_word(Harness& h);
void l1_3_smu_read(Harness& h);
void l2_1_node_id_map(Harness& h);
void l2_2_write_all_read_all(Harness& h);
void l2_4_walking_address(Harness& h);
void l2_5_dram_probe(Harness& h);
void l2_5b_dram_past_backing(Harness& h);
void l2_6a_load_dm_stub_one_node(Harness& h);
void l2_6_load_and_check(Harness& h);
void l3_0_canary_dm0(Harness& h);
void l2_3_partial_words(Harness& h);
void l3_1_start_one_dm(Harness& h, uint32_t dm);
void l3_2_hold_and_restart(Harness& h, uint32_t dm);
void l3_3_all_dms_together(Harness& h);
void l4_0_guard(Harness& h);
void l4_1_one_trisc_default(Harness& h, uint32_t k);
void l4_1_one_trisc_override(Harness& h, uint32_t k);
void l4_3_all_triscs(Harness& h);
void l5_1_full_node(Harness& h);
void l5_2_every_node(Harness& h);
void l5_3_core_sees_own_node(Harness& h);
void l5_4_l1_atomics(Harness& h);
void l5_5_port_consistency(Harness& h);
void l5_6_dm_starts_triscs(Harness& h);
void l5_7_rocc_smoke(Harness& h, uint32_t dm);
void l5_8_clock_gating(Harness& h);
void l6_1_self(Harness& h);
void l6_2_neighbour(Harness& h);
void l6_3_dram(Harness& h);
void l6_4_de(Harness& h);
void l6_5_matrix(Harness& h);
void l6_6_multicast_2x1(Harness& h);
void l6_7_noc_atomic(Harness& h);
void l6_8_att_addressing(Harness& h);
void l10_1_de_stub(Harness& h);

}  // namespace quasar_bringup
