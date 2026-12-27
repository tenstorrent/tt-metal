// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

template <typename DFB>
inline void fill_rotate_half_trans_mat_bfp8(DFB& cb) {
    constexpr uint32_t onetile = 1;
    cb.reserve_back(onetile);
    volatile tt_l1_ptr uint8_t* p = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(cb.get_write_ptr());
    for (uint32_t i = 0; i < 1088; ++i) {
        p[i] = 0;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        p[16 + r] = 127;
        p[320 + r * 16 + r] = 0x40;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        p[32 + r] = 127;
        p[576 + r * 16 + r] = 0xC0;
    }
    cb.push_back(onetile);
}

template <typename DFB>
inline void fill_rotate_half_trans_mat_bf16(DFB& cb) {
    constexpr uint32_t onetile = 1;
    constexpr uint16_t one_bf16 = 0x3F80;
    constexpr uint16_t neg_one_bf16 = 0xBF80;
    constexpr uint32_t face_elems = 16 * 16;

    cb.reserve_back(onetile);
    volatile tt_l1_ptr uint16_t* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb.get_write_ptr());
    for (uint32_t i = 0; i < 4 * face_elems; ++i) {
        tile[i] = 0;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        tile[1 * face_elems + r * 16 + r] = one_bf16;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        tile[2 * face_elems + r * 16 + r] = neg_one_bf16;
    }
    cb.push_back(onetile);
}

template <typename DFB>
inline void fill_rotate_half_trans_mat_fp32(DFB& cb) {
    constexpr uint32_t onetile = 1;
    constexpr uint32_t one_fp32 = 0x3F800000;
    constexpr uint32_t neg_one_fp32 = 0xBF800000;
    constexpr uint32_t face_elems = 16 * 16;

    cb.reserve_back(onetile);
    volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr());
    for (uint32_t i = 0; i < 4 * face_elems; ++i) {
        tile[i] = 0;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        tile[1 * face_elems + r * 16 + r] = one_fp32;
    }
    for (uint32_t r = 0; r < 16; ++r) {
        tile[2 * face_elems + r * 16 + r] = neg_one_fp32;
    }
    cb.push_back(onetile);
}

void kernel_main() {
    constexpr uint32_t trans_mat_cb_id = dfb::trans_mat;

    DataflowBuffer cb_trans_mat(trans_mat_cb_id);

    const uint32_t trans_mat_tile_size = cb_trans_mat.get_tile_size();
    if (trans_mat_tile_size == 4096) {
        fill_rotate_half_trans_mat_fp32(cb_trans_mat);
    } else if (trans_mat_tile_size == 2048) {
        fill_rotate_half_trans_mat_bf16(cb_trans_mat);
    } else {
        fill_rotate_half_trans_mat_bfp8(cb_trans_mat);
    }
}
