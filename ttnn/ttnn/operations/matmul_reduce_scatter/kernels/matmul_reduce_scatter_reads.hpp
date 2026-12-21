// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — the W DRAM reads on NoC1, issued by the writer RISC (BRISC).
//
// NoC ownership: every DRAM read on NoC0 (the multicast NoC) is the reader's (NCRISC), issued as before, never
// while its own multicast is in flight; every DRAM read on NoC1 (the writer's NoC) is this agent's. The reader owns
// the W windows (CB producer) and their multicasts: for every W window it reserves (current step or look-ahead) it
// publishes a GO count; this agent, pumped from every wait of the writer, issues the NoC1 reads of the W parts the
// core sends into that window (one transaction id per step) and publishes a DONE count once they landed. The reader
// waits for DONE instead of a read barrier, so a W sender's read issue (blocking on DRAM back-pressure, ~2 us per
// 48-tile part when every W sender reads at once) overlaps its multicast instead of sitting between the barrier and
// the multicast.
//
// Handoff words (program semaphores, this core only; zeroed by the agent at the end of every call):
//   ROLE  (reader -> agent): PUBLISHED | the W parts this core sends (from its multicast senders): W0 W1
//   GO    (reader -> agent): W windows reserved (steps; their previous multicast flushed)
//   DONE  (agent -> reader): steps whose agent reads landed (every earlier agent step landed too)
// LOOKAHEAD_AFTER_BARRIER: a step's reads start only once the earlier steps' landed (the fill: every sender's first
// window gets the DRAM to itself).
//
// Raw-API note: the issue is non-blocking (a command-buffer readiness check before each one-packet read) and the
// landing a per-transaction-id poll, so a pump never stalls the writer's handoff; no kernel_lib helper splits one
// read stream across two RISCs. Hazard (hardware): a unicast submitted on a NoC while another command buffer of the
// same NIU holds an open LINKED multicast deadlocks (tt_metal/hw/inc/internal/debug/sanitize.h: "Submitting a
// non-mcast transaction if there's a linked transaction on any cmd_buf will cause a deadlock"), and the multicast
// helper links every payload to its flag (mcast_pipe.inl send_data_, DataReadySignal::Flag). This RISC's reads on
// NoC0 can land inside the reader's NoC0 linked window: measured hangs (focus case, 2026-12-18) in DM_DEDICATED_NOC
// and in DM_DYNAMIC_NOC (per-RISC command buffers do not help). Hence the one-NoC-per-RISC rule above: NoC0 reads stay
// the reader's, issued in its own program order.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_args.hpp"

namespace matmul_reduce_scatter::reads {

constexpr uint32_t SEM_ROLE = sem::READS_ROLE, SEM_GO = sem::READS_GO, SEM_DONE = sem::READS_DONE;
constexpr uint32_t PUBLISHED = 1u << 31;
constexpr uint32_t ROLE_W0 = 1, ROLE_W1 = 2;
constexpr uint8_t AGENT_NOC = 1;  // the writer's NoC; the reader multicasts on NoC0
constexpr uint32_t NUM_TRIDS = 4;

FORCE_INLINE uint32_t l1_load(uint32_t addr) {
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE void l1_store(uint32_t addr, uint32_t v) { *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = v; }

// NoC of W part `part1` at `step` for W_READ_NOC `mode`: 0 / 1 = every W read on that NoC; 2 = part 0 (first k
// rows) on NoC0, part 1 on NoC1; 4 = as 2 for the first window only, NoC1 afterwards. NoC1 reads are the agent's.
FORCE_INLINE constexpr uint8_t w_noc_of(uint32_t mode, uint32_t step, bool part1) {
    if (mode <= 1) {
        return mode;
    }
    if (mode == 4 && step != 0) {
        return 1;
    }
    return part1 ? 1 : 0;
}
FORCE_INLINE constexpr bool w_by_agent(uint32_t mode, uint32_t step, bool part1) {
    return w_noc_of(mode, step, part1) == AGENT_NOC;
}
// some W read is the agent's (else both kernels compile the handoff out: the reader's original path)
FORCE_INLINE constexpr bool agent_on(uint32_t mode) { return mode != 0; }

// RD: offset of a reader_ct block (+ the A and W TensorAccessorArgs) in this kernel's compile-time args
template <uint32_t RD>
struct Agent {
    static constexpr uint32_t cb_w = get_compile_time_arg_val(RD + reader_ct::CB_WEIGHT_K_WINDOW);
    static constexpr uint32_t core_n = get_compile_time_arg_val(RD + reader_ct::CORE_N);
    static constexpr uint32_t kb = get_compile_time_arg_val(RD + reader_ct::KB);
    static constexpr uint32_t nkb = get_compile_time_arg_val(RD + reader_ct::NUM_K_BLOCKS);
    static constexpr uint32_t Nt = get_compile_time_arg_val(RD + reader_ct::NT);
    static constexpr uint32_t w_col_per_block = get_compile_time_arg_val(RD + reader_ct::W_COL_PER_BLOCK);
    static constexpr bool resident_w = get_compile_time_arg_val(RD + reader_ct::RESIDENT_W) != 0;
    static constexpr uint32_t num_entries = get_compile_time_arg_val(RD + reader_ct::NUM_ENTRIES);
    static constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(RD + reader_ct::W_TILE_BYTES);
    static constexpr uint32_t w_cap = get_compile_time_arg_val(RD + reader_ct::W_CAP_WINDOWS);
    static constexpr uint32_t w_split = get_compile_time_arg_val(RD + reader_ct::W_SPLIT);
    static constexpr uint32_t prefetch_steps = get_compile_time_arg_val(RD + reader_ct::PREFETCH_STEPS);
    static constexpr bool after_landed = get_compile_time_arg_val(RD + reader_ct::LOOKAHEAD_AFTER_BARRIER) != 0;
    static constexpr uint32_t w_noc_mode = get_compile_time_arg_val(RD + reader_ct::W_READ_NOC);
    static constexpr uint32_t num_waves = get_compile_time_arg_val(RD + reader_ct::NUM_WAVES);
    static constexpr uint32_t num_chunks = get_compile_time_arg_val(RD + reader_ct::NUM_CHUNKS);
    static constexpr uint32_t n_inner = get_compile_time_arg_val(RD + reader_ct::N_INNER);
    static constexpr bool m_outer = get_compile_time_arg_val(RD + reader_ct::M_OUTER) != 0;
    static constexpr uint32_t chunk_n = get_compile_time_arg_val(RD + reader_ct::CHUNK_N);
    static constexpr uint32_t block_n = get_compile_time_arg_val(RD + reader_ct::BLOCK_N);
    static constexpr auto a_args = TensorAccessorArgs<RD + reader_ct::COUNT>();
    static constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    static constexpr uint32_t num_steps = num_chunks * num_entries * nkb;
    static constexpr uint32_t w_win_bytes = kb * core_n * w_tile_bytes;
    static constexpr bool enabled = agent_on(w_noc_mode);
    static_assert(get_compile_time_arg_val(RD + reader_ct::A_READ_NOC) != AGENT_NOC, "A reads are the reader's");
    static_assert(prefetch_steps + 1 <= NUM_TRIDS, "a trid is reused only once its step landed");
    static_assert(num_steps < (1u << 16), "GO / DONE count steps in 16 bits");

    using WAcc = decltype(TensorAccessor(w_args, 0u, 0u));

    WAcc w_acc;
    uint32_t col0, waves_idx, entries_idx;
    uint32_t role_addr, go_addr, done_addr;
    uint32_t w_base;
    bool known = false;
    bool sends[2] = {false, false};
    uint32_t next = num_steps;  // next step to issue
    uint32_t land = num_steps;  // oldest issued step not yet reported (== next: none in flight)
    bool active = false;        // next's reads are being issued
    uint32_t o = 0, o_end = 0, in = 0, in_end = 0, page0 = 0, dst0 = 0;  // issue cursor: k row o, column in
    uint32_t cur_trid = 0;

    Agent(uint32_t w_addr, uint32_t col0_, uint32_t waves_idx_, uint32_t entries_idx_) :
        w_acc(TensorAccessor(w_args, w_addr, w_tile_bytes)),
        col0(col0_),
        waves_idx(waves_idx_),
        entries_idx(entries_idx_),
        role_addr(get_semaphore(SEM_ROLE)),
        go_addr(get_semaphore(SEM_GO)),
        done_addr(get_semaphore(SEM_DONE)),
        w_base(get_write_ptr(cb_w)) {}  // window slot 0 (no RISC of this core has reserved yet at launch)

    // the agent reads some W of step t on this core
    bool mine(uint32_t t) const {
        if (resident_w) {
            const uint32_t eg = t / nkb;
            if (!(eg % num_entries == 0 && (eg / num_entries) % n_inner == 0)) {
                return false;  // a resident W window is re-credited, not read
            }
        }
        return (sends[0] && w_by_agent(w_noc_mode, t, false)) || (sends[1] && w_by_agent(w_noc_mode, t, true));
    }
    uint32_t next_mine(uint32_t t) const {
        while (t < num_steps && !mine(t)) {
            ++t;
        }
        return t;
    }
    static uint32_t trid_of(uint32_t t) { return 1 + t % NUM_TRIDS; }
    static uint32_t wave_valid(uint32_t valid, uint32_t off, uint32_t ext) {
        return valid <= off ? 0u : (valid - off < ext ? valid - off : ext);
    }

    // the step's first page, window slot and k-row range (the reader's issue_w walk for the agent's parts)
    void begin() {
        const uint32_t t = next;
        const uint32_t e = (t / nkb) % num_entries;
        const uint32_t wave = get_common_arg_val<uint32_t>(waves_idx + e % num_waves);
        const uint32_t blk = get_common_arg_val<uint32_t>(entries_idx + reader_rt::ENTRY_WORDS * e) & 0xFFFF;
        const uint32_t c = t / nkb / num_entries;
        const uint32_t ci = m_outer ? c % n_inner : c / n_inner;
        const uint32_t col_off = (wave >> 8) & 0xFF;
        const uint32_t c0 = ci * chunk_n;
        const uint32_t ext = block_n - c0 < chunk_n ? block_n - c0 : chunk_n;
        const uint32_t n_valid = ext <= col0 ? 0u : ext - col0;
        page0 = (t % nkb) * kb * Nt + blk * w_col_per_block + ci * chunk_n + col0 + col_off;
        dst0 = w_base + (t % w_cap) * w_win_bytes;
        const bool p0 = sends[0] && w_by_agent(w_noc_mode, t, false);
        const bool p1 = sends[1] && w_by_agent(w_noc_mode, t, true);
        o = p0 ? 0 : w_split;
        o_end = p1 ? kb : w_split;
        in = 0;
        in_end = wave_valid(n_valid, col_off, wave >> 24);
        if (in_end == 0) {
            o = o_end;  // nothing valid in this window
        }
        if (trid_of(t) != cur_trid) {
            cur_trid = trid_of(t);
            noc_async_read_set_trid(cur_trid, AGENT_NOC);
        }
        active = true;
    }

    // issue reads of the current step while the NoC accepts them; true once the whole step is issued
    bool issue() {
#ifdef MRS_ABL_NO_DRAM
        o = o_end;
#endif
        while (o < o_end) {
            if (!noc_cmd_buf_ready(AGENT_NOC, read_cmd_buf)) {
                return false;
            }
            noc_async_read_one_packet(
                w_acc.get_noc_addr(page0 + o * Nt + in, 0, AGENT_NOC),
                dst0 + (o * core_n + in) * w_tile_bytes,
                w_tile_bytes,
                AGENT_NOC);
            if (++in == in_end) {
                in = 0;
                ++o;
            }
        }
        return true;
    }

    // one non-blocking round: report landed steps, then issue what GO allows
    void pump() {
        if (!known) {
            const uint32_t role = l1_load(role_addr);
            if (!(role & PUBLISHED)) {
                return;
            }
            known = true;
            sends[0] = role & ROLE_W0;
            sends[1] = role & ROLE_W1;
            next = land = next_mine(0);
        }
        // landed, in order. A transaction-id count is read only once the read command buffer is idle, i.e. the NIU
        // has processed every issued read (as noc_async_read_barrier_with_trid does)
        if (land < next && noc_cmd_buf_ready(AGENT_NOC, read_cmd_buf)) {
            while (land < next && ncrisc_noc_read_with_transaction_id_flushed(AGENT_NOC, trid_of(land))) {
                l1_store(done_addr, land + 1);
                land = next_mine(land + 1);
            }
        }
        if (next >= num_steps) {
            return;
        }
        if (!active) {
            if (after_landed && land != next) {
                return;  // the earlier step's reads are still in flight
            }
            if (l1_load(go_addr) <= next) {
                return;  // window not reserved yet
            }
            begin();
        }
        if (issue()) {
            active = false;
            next = next_mine(next + 1);
        }
    }

    // the first window's reads, before the writer's own setup: the reader hands step 0 over at once (its window is
    // free at launch), so this returns as soon as they are issued (or at once if the agent reads none of step 0)
    void prime() {
        if constexpr (!enabled) {
            return;
        }
        do {
            pump();
        } while (!known || next == 0);
    }

    // drain, then zero the handoff words for the next call (the reader stopped reading DONE before its last
    // multicast, which compute consumed before this kernel's end; it wrote ROLE / GO before that)
    void finish() {
        if constexpr (!enabled) {
            return;
        }
        do {
            pump();
        } while (!known || land < num_steps);
        noc_async_read_set_trid(0, AGENT_NOC);
        l1_store(role_addr, 0);
        l1_store(go_addr, 0);
        l1_store(done_addr, 0);
    }
};

}  // namespace matmul_reduce_scatter::reads
