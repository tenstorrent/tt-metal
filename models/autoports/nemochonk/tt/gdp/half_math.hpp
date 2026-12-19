// SPDX-License-Identifier: Apache-2.0
#pragma once
// W1 uses raw16 pages, like the 16-bit probe in encoding/. The next
// unconditional format reconfiguration restores the normal W2 packer.
ALWI void half_pack([[maybe_unused]] uint32_t cb) {
#if NEMO_GDP_HALF == 2 && defined(TRISC_PACK)
    _llk_pack_reconfig_data_format_<true>(
        static_cast<uint32_t>(DataFormat::Float16_b),
        pack_dst_format[cb],
        get_local_cb_interface(cb).fifo_page_size,
        get_output_tile_c_dim(cb),
        get_output_num_faces(cb),
        get_output_partial_face(cb));
#endif
}
