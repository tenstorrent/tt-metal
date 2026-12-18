// SPDX-License-Identifier: Apache-2.0
// Reverse one sparse dispatch edge per non-root node, buffered in DRAM or a three-bank L1 ring.
// A wave contains different token blocks at each tree depth.
// Arguments: kernel_args.REVERSE_TREE_CT / REVERSE_TREE_RT / REVERSE_TREE_GATE_RT. CT_COUNTER (L1), CT_BUF (L1),
// CT_PAGES, CT_WAVES, CT_ACCESSORS: TensorAccessorArgs(src), (output), (list). TREE_READ / TREE_WRITE: RT_O_ADDR,
// RT_OUT_ADDR, RT_META_ADDR, RT_CHANNEL, RT_PEER_CHIP, RT_MESH_ID, RT_GATE_XY, RT_BANKS + i: staging core i's NoC
// x | y << 8 (TREE_CORES), TREE_WRITE: RT_BANKS + TREE_CORES the reverse port's, then the fabric connection.
// TREE_GATE: GATE_RT_PORTS + i: channel i's port core.
#include "api/dataflow/dataflow_api.h"
#ifdef TREE_WRITE
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
using namespace tt::tt_fabric::mesh::experimental;
#endif

void kernel_main() {
    constexpr uint32_t cnt = get_compile_time_arg_val(CT_COUNTER), B = get_compile_time_arg_val(CT_BUF),
                       pages = get_compile_time_arg_val(CT_PAGES), waves = get_compile_time_arg_val(CT_WAVES);
    auto w = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };
#ifdef TREE_GATE
    // Separate monotonically increasing counters allow an early packet from
    // the next wave without losing an increment or completing a wave early.
    uint32_t epoch = *w(cnt);
    for (uint32_t k = 0; k < waves; ++k) {
        ++epoch;
        // All eight readers have finished pulling the previous wave's
        // inputs. A neighbor can observe that fact via our next ack.
        noc_semaphore_wait_min(w(cnt + 9 * 64), epoch * 8);
        for (uint32_t i = 0; i < 8; ++i) {
            noc_semaphore_wait_min(w(cnt + (i + 1) * 64), epoch);
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(GATE_RT_PORTS + i);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, cnt), 1);
        }
        noc_async_atomic_barrier();
    }
    *w(cnt) = epoch;
#else
    constexpr uint32_t R = 7680, P = 8, slots = 24, table = B + 4096;
    constexpr auto a = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    [[maybe_unused]] const auto output = TensorAccessor(b, get_arg_val<uint32_t>(RT_OUT_ADDR), R);
    const uint32_t channel = get_arg_val<uint32_t>(RT_CHANNEL);
    auto records = w(table + (waves + 1) * 4);
    // Each rank is unique on its link and wave. A reader consumes wave
    // k in k+1, and k+2 acks carry the release before reuse in k+3.
    constexpr uint32_t banks = TREE_BANKS;
    auto landing = [&](uint32_t packed, uint32_t wave) -> uint64_t {
        const uint32_t slot = packed & 0x3fffffff;
        static_assert((TREE_CAP * TREE_CHANNELS) % TREE_CORES == 0);
        constexpr uint32_t rows_per_bank = TREE_CAP * TREE_CHANNELS / TREE_CORES;
        const uint32_t xy = get_arg_val<uint32_t>(RT_BANKS + slot % TREE_CORES);
        const uint32_t row = (wave % banks) * rows_per_bank + slot / TREE_CORES;
        return get_noc_addr(xy & 255, xy >> 8, TREE_L1 + row * R);
    };
#ifdef TREE_READ
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(RT_O_ADDR), R);
    const auto list = TensorAccessor(c, get_arg_val<uint32_t>(RT_META_ADDR), 4096);
    const uint32_t epoch = *w(cnt + 64);
    for (uint32_t i = 0; i < pages; ++i) {
        noc_async_read(list.get_noc_addr(channel * pages + i), table + i * 4096, 4096);
        if ((i & 15) == 15) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    *w(cnt + 128) = 1;
    const uint32_t data = get_write_ptr(0);
    const uint32_t wt = get_write_ptr(1);
    uint32_t pos = 0;
    auto publish = [](uint32_t n) {
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; ++j) {
            cb_push_back(1, 1);
            cb_push_back(0, 4);
        }
    };
    for (uint32_t k = 0, i = 0; k < waves; ++k) {
        if (k) {
            noc_semaphore_wait_min(w(cnt), epoch + k);
        }
        uint32_t pending = 0;
        const uint32_t end = w(table)[1 + k];
        for (; i < end; ++i) {
            const uint32_t packed = records[i * 2 + 1];
            auto* op = w(table) + (packed & 0xffffff);
            const uint32_t inputs = packed >> 24;
            for (uint32_t j = 0; j < inputs; ++j) {
                if (!pending) {
                    cb_reserve_back(0, P * 4);
                    cb_reserve_back(1, P);
                }
                const uint32_t q = op[2 * j];
                const uint64_t from = (q & 0x40000000) ? landing(q, epoch + k - 1) : src.get_noc_addr(q);
                noc_async_read(from, data + pos * 8192, R);
                const uint32_t bits = op[2 * j + 1];
                *w(wt + pos * 2048) = (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
                pos = pos + 1 == slots ? 0 : pos + 1;
                if (++pending == P) {
                    publish(P);
                    pending = 0;
                }
            }
        }
        if (pending) {
            publish(pending);
        }
        const uint32_t gate = get_arg_val<uint32_t>(RT_GATE_XY);
        noc_semaphore_inc(get_noc_addr(gate & 255, gate >> 8, cnt + 9 * 64), 1);
        noc_async_atomic_barrier();
    }
    noc_semaphore_wait_min(w(cnt), epoch + waves);
    *w(cnt + 64) = epoch + waves;
#else
    const uint32_t peer = get_arg_val<uint32_t>(RT_PEER_CHIP), mesh = get_arg_val<uint32_t>(RT_MESH_ID);
    const uint32_t gate = get_arg_val<uint32_t>(RT_GATE_XY);
    const uint64_t ack = get_noc_addr(gate & 255, gate >> 8, cnt + (channel + 1) * 64);
    size_t arg = RT_BANKS + TREE_CORES + 1;
    const uint32_t epoch = *w(cnt + 192);
    *w(cnt + 192) = epoch + waves;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    conn.open();
    auto hd = [](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(B + i * 256); };
    static_assert(sizeof(PACKET_HEADER_TYPE) <= 256);
    for (uint32_t i = 0; i < (P + 1) * 64; ++i) {
        w(B)[i] = 0;
    }
    for (uint32_t i = 0; i < P; ++i) {
        (void)fabric_set_unicast_route(hd(i), peer, mesh);
    }
    // Unlike DRAM, the receive scratch is reused by the preceding expert
    // program. Both endpoints have to enter this program before first use.
    const uint32_t reverse = get_arg_val<uint32_t>(RT_BANKS + TREE_CORES);
    const uint32_t launch = *w(cnt + 320) + 1;
    *w(cnt + 320) = launch;
    const uint64_t ready = get_noc_addr(reverse & 255, reverse >> 8, cnt + 256);
    fabric_unicast_noc_unicast_atomic_inc(
        &conn, hd(P), peer, mesh, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(ready, 1, true));
    noc_async_writes_flushed();
    noc_semaphore_wait_min(w(cnt + 256), launch);
    noc_semaphore_wait_min(w(cnt + 128), 1);
    invalidate_l1_cache();
    constexpr uint32_t result = 16;
    const uint32_t data = get_read_ptr(result);
    uint32_t pos = 0;
    for (uint32_t k = 0, i = 0; k < waves; ++k) {
        const uint32_t end = w(table)[1 + k];
        for (; i < end;) {
            const uint32_t n = end - i < P ? end - i : P;
            for (uint32_t j = 0; j < n; ++j, ++i) {
                const uint32_t target = records[i * 2];
                const uint64_t dst = (target & 0x40000000)
                                         ? landing(target, epoch + k)
                                         : tt::tt_fabric::addrgen_detail::get_noc_address(output, target, 0);
                hd(j)->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, R);
                cb_wait_front(result, (j + 1) * 4);
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(data + pos * 8192, R, reinterpret_cast<uint32_t>(hd(j)));
                pos = pos + 1 == slots ? 0 : pos + 1;
            }
            noc_async_writes_flushed();
            for (uint32_t j = 0; j < n; ++j) {
                cb_pop_front(result, 4);
            }
        }
        // Also order empty waves, which never wait for a result CB.
        if (k) {
            noc_semaphore_wait_min(w(cnt), epoch + k);
        }
        fabric_unicast_noc_unicast_atomic_inc(
            &conn, hd(P), peer, mesh, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(ack, 1, true));
        noc_async_writes_flushed();
    }
    *w(cnt + 128) = 0;
    conn.close();
    noc_async_full_barrier();
#endif
#endif
}
