// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_region_json.hpp"

#include <tt_stl/overloaded.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"

namespace tt::tt_fabric::decode::detail {

json make_inactive_region_json(const InactiveRegion& inactive) {
    json out;
    out["active"] = false;
    std::visit(
        ttsl::overloaded{
            [&](const InactiveL1& l1) {
                out["at"] = l1.bin_offset;
                out.update(visualizer::write_json(count_bytes(l1.bytes)));
            },
            [&](const InactiveRegister& stream_register) {
                out["at"] = stream_register.bin_offset;
                out["raw"] = stream_register.word;
            },
        },
        inactive);
    return out;
}

json make_unread_region_json(const Unread& unread) {
    json out;
    out["unread"] = visualizer::lower_enum_name(unread.code);
    return out;
}

}  // namespace tt::tt_fabric::decode::detail
