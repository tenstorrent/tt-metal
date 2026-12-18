// SPDX-License-Identifier: Apache-2.0
// Cross-chip sender of the sparse-MQA decode stage: one core per chip; BRISC sends forward (ranks above), NCRISC
// backward, each over its own fabric connection. A phase is ready when its program semaphore reaches a count (the
// group cores wrote their data into this core's buffer); ready phases are sent first come, first served (e.g. the q
// exchange goes out as soon as q landed, before or between the histogram rounds); a phase sends: fused write +
// atomic increment of a global semaphore at a destination core, to the chips at distances start .. start+range-1.
//
// Entry handshake (fused/README.md "Entry handshake"): the destinations are program CBs of the peers' leaders (cb_dm,
// cb_land), valid only once a peer has entered this program. Each RISC with chips in its direction waits until this
// chip's leaders entered (they signal s_entry at kernel start), announces it to the peers' CCL cores in its
// direction, and before the first send the waiter RISC waits for the entries of all nd - 1 peers (the other RISC
// follows its local s_entok).
//
// Per-core runtime args (each RISC): range of this direction (0 = no chips: return), number of phases, entry words
// (entry_sem address, s_entry id, leaders, CCL core x, y (virtual, the same on every chip), peers, 1 = waiter /
// 2 = follower, s_entok id), then per
// phase: wait semaphore id, wait count, number of packets, then per packet 8 words: source L1 address, bytes,
// destination x, y (virtual), destination L1 address, destination semaphore L1 address, start distance, range;
// then the fabric connection args.
#include "../../fused/kernels/ccl.hpp"

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if NC_DM
    using namespace tt::tt_fabric::linear::experimental;
    constexpr uint32_t PK = 8;
    uint32_t i = 0;
    const uint32_t range = get_arg_val<uint32_t>(i++);
    const uint32_t nph = get_arg_val<uint32_t>(i++);
    const uint32_t esem = get_arg_val<uint32_t>(i++);
    const uint32_t s_entry = get_arg_val<uint32_t>(i++);
    const uint32_t nlead = get_arg_val<uint32_t>(i++);
    const uint32_t wx = get_arg_val<uint32_t>(i++);
    const uint32_t wy = get_arg_val<uint32_t>(i++);
    const uint32_t npeers = get_arg_val<uint32_t>(i++);
    const uint32_t erole = get_arg_val<uint32_t>(i++);
    const uint32_t s_entok = get_arg_val<uint32_t>(i++);
    if (range == 0) {
        return;
    }
    // the connection args follow the phase tables
    constexpr uint32_t MAXPH = 8;
    uint32_t pofs[MAXPH];
    uint32_t conn = i;
    for (uint32_t p = 0; p < nph; ++p) {
        pofs[p] = conn;
        const uint32_t npk = get_arg_val<uint32_t>(conn + 2);
        conn += 3 + npk * PK;
    }
    size_t conn_arg = conn;
    tt::tt_fabric::WorkerToFabricEdmSender connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(conn_arg);
    connection.open();
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();
    // ---- entry handshake: this chip's leaders are in the program -> tell the peers of this direction; then wait for
    //      every peer's entry (waiter) or the waiter's signal (follower)
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s_entry)), nlead);
    ncf::ccl::entry_announce(connection, header, range, wx, wy, esem);
    if (erole == 1) {
        ncf::ccl::entry_wait(esem, npeers);
        noc_semaphore_inc(get_noc_addr(get_semaphore(s_entok)), 1);
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s_entok)), 1);
    }
    tr.mark(0x6E);
    uint32_t pending = (1u << nph) - 1;
    while (pending) {
        uint32_t p = 0;
        for (;; p = (p + 1 == nph) ? 0 : p + 1) {  // poll the pending phases
            if (!(pending >> p & 1)) continue;
            invalidate_l1_cache();
            const uint32_t wsem = get_arg_val<uint32_t>(pofs[p]);
            const uint32_t wcount = get_arg_val<uint32_t>(pofs[p] + 1);
            if (*ncf::sem_ptr(ncf::resolve_sem(wsem)) >= wcount) break;
        }
        pending &= ~(1u << p);
        i = pofs[p] + 2;
        const uint32_t npk = get_arg_val<uint32_t>(i++);
        tr.mark(0x60 + p);
        for (uint32_t k = 0; k < npk; ++k) {
            const uint32_t src = ncf::resolve_addr(get_arg_val<uint32_t>(i++));
            const uint32_t bytes = get_arg_val<uint32_t>(i++);
            const uint32_t x = get_arg_val<uint32_t>(i++);
            const uint32_t y = get_arg_val<uint32_t>(i++);
            const uint32_t dst = ncf::resolve_addr(get_arg_val<uint32_t>(i++));  // CB of the program (same address)
            const uint32_t sem = ncf::resolve_sem(get_arg_val<uint32_t>(i++));
            const uint32_t start = get_arg_val<uint32_t>(i++);
            const uint32_t rng = get_arg_val<uint32_t>(i++);
            noc_async_writes_flushed();
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &connection,
                header,
                src,
                bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, sem, 0), 1, true},
                static_cast<uint8_t>(start),
                static_cast<uint8_t>(rng));
        }
    }
    noc_async_writes_flushed();
    connection.close();
    tr.mark(0x6F);
#endif
}
