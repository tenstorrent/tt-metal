// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
void kernel_main() {
    constexpr uint32_t h = get_named_compile_time_arg_val("h");
    constexpr uint32_t wire = get_named_compile_time_arg_val("wire");
    const uint32_t bytes = get_tile_size(h);
    auto* clocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    auto now = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    clocks[4] = now();
    const uint32_t x = get_arg_val<uint32_t>(1);
    const uint32_t y = get_arg_val<uint32_t>(2);
    const uint32_t opposite = get_arg_val<uint32_t>(3);
    const uint32_t forward = get_arg_val<uint32_t>(4);
    const uint32_t ready = get_arg_val<uint32_t>(5);
    const uint32_t direct = get_arg_val<uint32_t>(6);
    const uint32_t far = get_arg_val<uint32_t>(7);
    const uint32_t output = get_arg_val<uint32_t>(8);
    const uint32_t chip = get_arg_val<uint32_t>(14);
    const uint32_t mesh = get_arg_val<uint32_t>(15);
    const uint32_t base = get_write_ptr(wire);
    size_t index = 16;
    auto connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    connection.open_start();
    PacketHeaderPool::reset();
    constexpr uint32_t group = 8;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[group + 1];
    for (auto& header : headers) {
        header = PacketHeaderPool::allocate_header();
        (void)fabric_set_unicast_route(header, chip, mesh);
    }
    connection.open_finish();
    auto* control = headers[group];
    control->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{get_noc_addr(x, opposite, ready), 1, true});
    connection.wait_for_empty_write_slot();
    connection.send_payload_flush_blocking_from_address(
        reinterpret_cast<uint32_t>(control), sizeof(PACKET_HEADER_TYPE));
    auto wait = [](uint32_t a, uint32_t n) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a), n);
    };
    wait(ready, 1);
    noc_semaphore_inc(get_noc_addr(ready), 0u - 1);
    uint32_t slot = 0;
    auto send = [&](uint32_t src, uint32_t dst, uint32_t tiles, uint32_t event) {
        for (uint32_t i = 0; i < tiles; i += 3) {
            if (slot == group) {
                noc_async_writes_flushed();
                slot = 0;
            }
            auto* header = headers[slot++];
            const uint32_t count = tiles - i < 3 ? tiles - i : 3;
            const auto target = get_noc_addr(x, y, base + (dst + i) * bytes);
            if (i + count == tiles) {
                header->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{target, get_noc_addr(x, y, event), 1, true}, count * bytes);
            } else {
                header->to_noc_unicast_write(NocUnicastCommandHeader{target}, count * bytes);
            }
            connection.wait_for_empty_write_slot();
            connection.send_current_slot_non_blocking(
                src + i * bytes, count * bytes, reinterpret_cast<uint32_t>(header));
        }
    };
    const uint32_t produced = get_semaphore(get_named_compile_time_arg_val("produced"));
    for (uint32_t j = 0; j < 10; ++j) {
        wait(produced, j + 1);
        send(base + j * 8 * bytes, 80 + j * 8, 8, direct);
    }
    clocks[5] = now();
    for (uint32_t j = 0; j < 5; ++j) {
        const uint32_t row = get_arg_val<uint32_t>(9 + j);
        wait(direct, row + 1);
        send(base + (80 + row * 8) * bytes, 160 + j * 8, 8, far);
    }
    clocks[6] = now();
    wait(get_semaphore(get_named_compile_time_arg_val("consumed")), 1);
    noc_semaphore_inc(get_noc_addr(direct), 0u - 10);
    for (uint32_t j = 0; j < (forward ? 2u : 3u); ++j) {
        wait(get_semaphore(get_named_compile_time_arg_val("y_ready") + j), 48);
        for (uint32_t t = 0; t < 48; t += 12) {
            send(get_write_ptr(h) + (j * 48 + t) * bytes, 200 + j * 48 + t, 12, output);
        }
    }
    noc_async_write_barrier();
    connection.close_start();
    noc_async_atomic_barrier();
    connection.close_finish();
    clocks[7] = now();
}
