// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/data_formats/data_format.hpp>

namespace ttnn::prim {

// The typecast compute kernel takes the input and output formats as template arguments and casts them to the
// DataFormat of the architecture it compiles for. On Quasar some host enumerators differ from the hardware codes
// (tensix_types.h): passed as host values they name another format or none, e.g. host UInt8 = 30 is no Quasar
// format, and host MxInt4 = 16 is Quasar Fp8P. The JIT remaps the DFB formats with host_data_format_to_hw
// (tt_metal/impl/data_format/hw_data_format.cpp), which ttnn cannot include; keep this table in sync with it.
inline std::uint32_t typecast_kernel_data_format(tt::DataFormat format, bool is_quasar) {
    if (is_quasar) {
        switch (format) {
            case tt::DataFormat::Int16: return 9;
            case tt::DataFormat::MxFp4_2x_B: return 24;
            case tt::DataFormat::MxInt8: return 2;
            case tt::DataFormat::MxInt4: return 3;
            case tt::DataFormat::MxInt2: return 11;
            case tt::DataFormat::UInt8: return 17;
            case tt::DataFormat::Fp8_e4m3: return 16;
            default: break;
        }
    }
    return static_cast<std::uint32_t>(format);
}

}  // namespace ttnn::prim
