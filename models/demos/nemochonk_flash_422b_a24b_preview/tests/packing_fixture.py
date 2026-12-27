# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


def flash_plan(experts):
    # Synthetic bank placement with the eight K partitions and six output column groups.
    return dict(
        nongated=True,
        gate_up_pairs_per_core=4,
        column_groups_per_weight_slot=7,
        gate_up_weight_slots=8,
        gate_up_k_blocks=6,
        down_core_count=48,
        down_k_tiles=28,
        down_k_first=[28 * s for s in range(8) for _ in range(6)],
        down_columns_per_core=[8] * 48,
        down_first_columns=[8 * t for t in range(6)] * 8,
        dram_banks=8,
        down_weight_region_tiles=32 * experts,
        down_weight_regions_per_bank=48,
        down_bank_patterns=[list(range(8))] * 48,
        down_weight_region_bases=list(range(48)),
    )
