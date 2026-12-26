// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each gate worker visits 32 columns in increasing token-independent
// expert order. The four-way top-six merge takes the earliest shard on
// tied scores. Together these implement the scalar strict comparison.
struct GateItem {
    int32_t key;
    uint32_t id;
    uint32_t value;
};

inline void gate_candidates(uint32_t shard, uint32_t row = 0) {
#ifdef ROUTE_UNION
    // B16 uses just the first two faces, each with 16 FP32 values per row.
    auto raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12) + 4096 * shard + 64 * row);
#else
    auto raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(10));
#endif
    auto bias = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(11));
    auto sorted = reinterpret_cast<volatile tt_l1_ptr GateItem*>(get_write_ptr(9));
#ifdef PACKED_RANK
    rank_gate<1>(raw, bias, [&](uint32_t j, uint32_t key, uint32_t id, uint32_t value) {
        // The original four-way merge compares signed keys.
        sorted[j].key = static_cast<int32_t>(key ^ 0x80000000u);
        sorted[j].id = id;
        sorted[j].value = value;
    });
#else
    for (uint32_t i = 0; i < 6; i++) {
        sorted[i].key = -2147483647;
        sorted[i].id = 0;
        sorted[i].value = 0;
    }
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t addr = i / 16 * 256 + i % 16;
        const int32_t value = q24(raw[addr]);
        const int32_t key = value + q24(bias[addr]);
        if (key > sorted[5].key) {
            uint32_t pos = 5;
            while (pos && sorted[pos - 1].key < key) {
                sorted[pos].key = sorted[pos - 1].key;
                sorted[pos].id = sorted[pos - 1].id;
                sorted[pos].value = sorted[pos - 1].value;
                pos--;
            }
            sorted[pos].key = key;
            sorted[pos].id = shard * 32 + i;
            sorted[pos].value = value;
        }
    }
#endif
#ifdef ROUTE_UNION
    noc_async_write(get_write_ptr(9), peer_addr(row, get_write_ptr(9) + 512 + shard * 96), 96);
#else
    noc_async_write(get_write_ptr(9), peer_addr(0, get_write_ptr(12) + shard * 96), 96);
#endif
}

inline void merge_gate(uint32_t source, uint32_t* ids, uint32_t* vals) {
    const auto list = reinterpret_cast<volatile tt_l1_ptr GateItem*>(source);
    uint32_t heads[4] = {0, 8, 16, 24};
    for (uint32_t i = 0; i < 6; i++) {
        uint32_t top = 0;
        int32_t best = list[heads[0]].key;
        for (uint32_t j = 1; j < 4; j++) {
            int32_t next = list[heads[j]].key;
            if (next > best) {
                top = j;
                best = next;
            }
        }
        const uint32_t item = heads[top]++;
        ids[i] = list[item].id;
        vals[i] = list[item].value;
    }
}
