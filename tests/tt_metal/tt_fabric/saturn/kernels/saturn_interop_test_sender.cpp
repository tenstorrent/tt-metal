// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Names one set of destinations four ways on Saturn -- linear (1D) multicast hops, mesh (2D) unicast chip ids, a mesh
// multicast rectangle, an a2a device list -- and sends a write (slots 0-3) and an atomic increment (slots 4-7) each
// way, then sets its local done word to 1. The host checks every slot lands on the same nodes, once.
//
// Runtime args: dst_x, dst_y, dst_base, src_base, done_l1, line_dir, line_start, line_range, rect (e|w<<8|n<<16|s<<24),
//   num_devs, dev[0..7].

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"
#include "saturn_api_test_common.hpp"

namespace lin = tt::tt_fabric::linear::experimental;
namespace m2d = tt::tt_fabric::mesh::experimental;
namespace ata = tt::tt_fabric::a2a::experimental;
using namespace saturn_api_test;

void kernel_main() {
    uint32_t i = 0;
    const SlotCommands cmds{get_vararg(i++), get_vararg(i++), get_vararg(i++), get_vararg(i++)};
    const uint32_t done_l1 = get_vararg(i++);
    const uint8_t line_dir = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t line_start = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t line_range = static_cast<uint8_t>(get_vararg(i++));
    const uint32_t rect = get_vararg(i++);
    const m2d::MeshMcastRange range{
        static_cast<uint8_t>(rect & 0xFF),
        static_cast<uint8_t>((rect >> 8) & 0xFF),
        static_cast<uint8_t>((rect >> 16) & 0xFF),
        static_cast<uint8_t>((rect >> 24) & 0xFF)};
    const uint32_t num_devs = get_vararg(i++);
    uint8_t devs[8];
    for (uint32_t d = 0; d < 8; d++) {
        devs[d] = static_cast<uint8_t>(get_vararg(i++));
    }

    tt::tt_fabric::saturn::SaturnWorkerSender sender;
    sender.init_from_connection_record(line_dir);
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();

    for (uint32_t pass = 0; pass < 2; pass++) {
        const uint32_t k = pass * 4;
        if (pass == 0) {
            lin::fabric_multicast_noc_unicast_write(
                &sender, header, cmds.src(k), kPayloadBytes, cmds.write(k), line_start, line_range);
            for (uint32_t d = 0; d < num_devs; d++) {
                m2d::fabric_unicast_noc_unicast_write(
                    &sender, header, devs[d], 0, cmds.src(k + 1), kPayloadBytes, cmds.write(k + 1));
            }
            m2d::fabric_multicast_noc_unicast_write(
                &sender, header, 0, 0, range, cmds.src(k + 2), kPayloadBytes, cmds.write(k + 2));
            ata::fabric_multicast_noc_unicast_write(
                0, cmds.src(k + 3), kPayloadBytes, cmds.write(k + 3), ata::DstDevIds(devs, num_devs));
        } else {
            lin::fabric_multicast_noc_unicast_atomic_inc(&sender, header, cmds.atomic_inc(k), line_start, line_range);
            for (uint32_t d = 0; d < num_devs; d++) {
                m2d::fabric_unicast_noc_unicast_atomic_inc(&sender, header, devs[d], 0, cmds.atomic_inc(k + 1));
            }
            m2d::fabric_multicast_noc_unicast_atomic_inc(&sender, header, 0, 0, range, cmds.atomic_inc(k + 2));
            ata::fabric_multicast_noc_unicast_atomic_inc(0, cmds.atomic_inc(k + 3), ata::DstDevIds(devs, num_devs));
        }
    }

    signal_done(done_l1);
}
