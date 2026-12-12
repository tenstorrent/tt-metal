// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Once-per-round and rare work, shared by every loop: termination, router commands, the heartbeat, the streaming
// profiler's clock sync and the context switch. Each is a small function of its own, called out of line between rounds,
// so editing it never changes a loop's per-pass code (per-round work inlined into a loop lets an unrelated edit re-lay
// out the whole loop).
//
// Context switch. The context-switch master (the ERISC with enable_context_switch, ERISC 0) hands the core to the base
// firmware when idle, and runs router commands (PAUSE, DRAIN, RETRAIN). On a two-ERISC router the other ERISC must not
// route meanwhile, so the master first raises RETRAIN_INTENT in a shared stream scratch register and waits for the
// other's INTENT_ACK; the other parks until RETRAIN_COMPLETE, acks it, and resumes at NORMAL_EXECUTION.

#include "tt_metal/fabric/hw/inc/tt_fabric_utils.h"
#if defined(PROFILE_STREAMING) && defined(ARCH_BLACKHOLE)
#include "tt_metal/impl/streaming_profiler/kernels/link_sync.hpp"
#endif

#include "router_common.hpp"

namespace fabric_router {

enum class ContextSwitchState : uint32_t {
    NORMAL_EXECUTION = 0,  // set by the master at init; the default
    RETRAIN_INTENT = 1,    // master: about to switch; wait for the other ERISC
    INTENT_ACK = 2,        // other ERISC: parked
    RETRAIN_COMPLETE = 3,  // master: switch done
    COMPLETE_ACK = 4,      // other ERISC: resuming
};

FORCE_INLINE uint32_t context_switch_state() { return read_stream_scratch_register<ETH_RETRAIN_LINK_SYNC_STREAM_ID>(); }
FORCE_INLINE void set_context_switch_state(ContextSwitchState s) {
    write_stream_scratch_register<ETH_RETRAIN_LINK_SYNC_STREAM_ID>(static_cast<uint32_t>(s));
}

constexpr bool is_context_switch_master = enable_context_switch;

// At init, before the ERISCs' first sync: the context-switch register in its start state, where this router switches.
FORCE_INLINE void init_context_switch_state() {
    if constexpr (is_context_switch_master) {
        set_context_switch_state(ContextSwitchState::NORMAL_EXECUTION);
    }
}

FORCE_INLINE tt_l1_ptr RouterStateManager* router_state() {
    return const_cast<tt_l1_ptr RouterStateManager*>(&l1_routing_table().state_manager);
}

FORCE_INLINE bool terminating() {
    return got_immediate_termination_signal<ENABLE_RISC_CPU_DATA_CACHE>(termination_signal());
}

FORCE_INLINE volatile tt_l1_ptr InterDomainRouterControl* inter_domain_control() {
    return reinterpret_cast<volatile tt_l1_ptr InterDomainRouterControl*>(inter_domain_ctrl_addr);
}

constexpr bool is_teardown_master = MY_ERISC_ID == 0 || NUM_ACTIVE_ERISCS == 1;  // a single ERISC may be ERISC 1

// Inter-domain, in SERVICE_TRAFFIC: the request word this ERISC serves, set at the start of the service (the finished
// CONNECT request) and by ends_service.
uint32_t served_request;

// A request word newer than served_request: true for DISCONNECT and FORCE_DISCONNECT. Any other request, an ABORT or
// NONE whose connect is over, is finished by the teardown master (the one writer of command_ack) and served from then
// on.
__attribute__((noinline, cold)) bool ends_service(uint32_t request) {
    const InterDomainCommand command = inter_domain_command_of(request);
    if (command == InterDomainCommand::DISCONNECT || command == InterDomainCommand::FORCE_DISCONNECT) {
        return true;
    }
    if constexpr (is_teardown_master) {
        inter_domain_control()->command_ack = request;
    }
    served_request = request;
    return false;
}

// The request word compared with served_request; ends_service runs once per newer request, and for a DISCONNECT or
// FORCE_DISCONNECT at every check until the service loops have unwound.
FORCE_INLINE bool disconnect_requested() {
    if constexpr (is_inter_domain_router) {
        const uint32_t request = inter_domain_control()->command;
        return request != served_request && ends_service(request);
    } else {
        return false;
    }
}

FORCE_INLINE bool keep_running() { return !terminating() && !disconnect_requested(); }

FORCE_INLINE uint32_t inter_domain_request() {
    router_invalidate_l1_cache<ENABLE_RISC_CPU_DATA_CACHE>();
    return inter_domain_control()->command;
}
// Stores `value` to `word` and returns once a load of it reads `value`, so the store is in L1 before any later store
// (a sync request another ERISC answers by reading it, a TX queue command that sends it). A load whose result is not
// used, or a fence, does not order them.
template <typename T>
FORCE_INLINE void store_in_l1(volatile T& word, T value) {
    word = value;
    while (word != value) {
    }
}

FORCE_INLINE void set_inter_domain_state(InterDomainState s) { store_in_l1(inter_domain_control()->state, s); }

// Wait until the context-switch register reads `s`, or termination or disconnect.
FORCE_INLINE void wait_for_context_switch_state(ContextSwitchState s) {
    while (context_switch_state() != static_cast<uint32_t>(s)) {
        if (!keep_running()) {
            return;
        }
    }
}

// Master: park the other ERISC, run `f`, release it.
template <typename F>
FORCE_INLINE void with_other_erisc_parked(F&& f) {
    if constexpr (NUM_ACTIVE_ERISCS > 1) {
        set_context_switch_state(ContextSwitchState::RETRAIN_INTENT);
        wait_for_context_switch_state(ContextSwitchState::INTENT_ACK);
        f();
        set_context_switch_state(ContextSwitchState::RETRAIN_COMPLETE);
        wait_for_context_switch_state(ContextSwitchState::COMPLETE_ACK);
        set_context_switch_state(ContextSwitchState::NORMAL_EXECUTION);
    } else {
        f();
    }
}

// Non-master: park while the master switches. After the ack, wait for the register to leave COMPLETE_ACK, not for
// NORMAL_EXECUTION: the master may already have moved on to its next RETRAIN_INTENT (a PAUSE right after a switch),
// which the next round's check then acknowledges.
FORCE_INLINE void follow_context_switch() {
    if (context_switch_state() == static_cast<uint32_t>(ContextSwitchState::RETRAIN_INTENT)) {
        set_context_switch_state(ContextSwitchState::INTENT_ACK);
        wait_for_context_switch_state(ContextSwitchState::RETRAIN_COMPLETE);
        set_context_switch_state(ContextSwitchState::COMPLETE_ACK);
        while (context_switch_state() == static_cast<uint32_t>(ContextSwitchState::COMPLETE_ACK)) {
            if (!keep_running()) {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Rounds
// ---------------------------------------------------------------------------------------------------------------------

// Whether to run another round: no termination or disconnect, and (master) no router command pending.
__attribute__((noinline)) bool next_round() {
    if constexpr (is_context_switch_master || NUM_ACTIVE_ERISCS == 1) {
        return keep_running() && !router_state()->is_non_run_command_pending();
    } else {
        return keep_running();
    }
}

// Every loop's per-round bookkeeping: the heartbeat's count and the rounds since the last send attempt. It lives in
// memory (end_round takes it by reference, out of line), so the loops' registers stay free for per-pass state; the
// loops touch it once per round.
struct RoundCounters {
    uint16_t heartbeat = 0;
    uint32_t idle_rounds = 0;
};

// The heartbeat, the streaming profiler's clock sync, then the context switch: the master hands the core to the base
// firmware every SWITCH_INTERVAL rounds, or under IDLE_CONTEXT_SWITCHING after that many without a send attempt; the
// other ERISC follows. Returns whether the base firmware ran here (it may have used the command buffers).
__attribute__((noinline)) bool end_round(RoundCounters& counters, bool send_attempted) {
    if ((++counters.heartbeat & (HEARTBEAT_INTERVAL - 1)) == 0) {
        *reinterpret_cast<volatile uint32_t*>(heartbeat_addr) = HEARTBEAT_SIGNATURE | counters.heartbeat;
    }
#if defined(PROFILE_STREAMING) && defined(ARCH_BLACKHOLE)
    // The streaming profiler's clock sync port on this link (link_sync.hpp): the host gives one ERISC of a synced link
    // a role (ERISC 0, whatever router program it runs) and every other ERISC a hook that does nothing. The port sends
    // on a TX queue of its own; it serves a round of stamped frames when one is due, checked every few rounds.
    link_sync::RouterHook::step(counters.heartbeat);
#endif
    if constexpr (is_context_switch_master) {
        if (IDLE_CONTEXT_SWITCHING && send_attempted) {
            counters.idle_rounds = 0;
        } else if (counters.idle_rounds++ > SWITCH_INTERVAL) {
            counters.idle_rounds = 0;
            with_other_erisc_parked([] { run_routing_without_noc_sync(); });
            return true;
        }
    } else {
        follow_context_switch();
    }
    return false;
}

// Router commands (master only): PAUSE parks the router until RUN, running DRAIN and RETRAIN when asked. DRAIN and
// RETRAIN wait for the host's next command through a volatile pointer: their loops call nothing, so a plain load would
// be read once before the loop.
void run_drain(volatile tt_l1_ptr RouterStateManager* state) {
    state->state = RouterState::DRAINING;
    ASSERT(false);  // not implemented
    while (state->command == RouterCommand::DRAIN && !terminating()) {
    }
}

void run_retrain(volatile tt_l1_ptr RouterStateManager* state) {
    state->state = RouterState::RETRAINING;
    run_routing_without_noc_sync();
    while (state->command == RouterCommand::RETRAIN && !terminating()) {
    }
}

// Cold (GCC: optimized for size, placed apart): it runs only when the host sends a router command.
__attribute__((noinline, cold)) void run_router_command() {
    auto* state = router_state();
    if (state->command == RouterCommand::PAUSE) {
        with_other_erisc_parked([state] {
            while (!terminating()) {
                state->state = RouterState::PAUSED;
                const RouterCommand command = state->command;
                if (command == RouterCommand::RUN) {
                    break;
                } else if (command == RouterCommand::PAUSE) {
                    run_routing_without_noc_sync();
                } else if (command == RouterCommand::DRAIN) {
                    run_drain(state);
                } else if (command == RouterCommand::RETRAIN) {
                    run_retrain(state);
                }
            }
        });
    } else {
        ASSERT(false);
    }
}

// The master's router command check, made only before a run of rounds: true when the command is RUN; otherwise runs
// the command and returns false. The run ends when another command is pending (next_round); during it, end_round still
// hands the core to the base firmware every SWITCH_INTERVAL rounds (or after that many rounds without a send under
// IDLE_CONTEXT_SWITCHING), and the other ERISC follows.
__attribute__((noinline)) bool start_running() {
    auto* state = router_state();
    if (state->command == RouterCommand::RUN) {
        state->state = RouterState::RUNNING;
        return true;
    }
    run_router_command();
    return false;
}

// An ERISC with nothing to service (channel trimming can leave one: on a two-ERISC router, every sender channel or
// every receiver channel unused in the capture): rounds without passes, so it still runs the router commands (the
// master), the heartbeat, the context switch and termination.
__attribute__((noinline)) void run_idle() {
    RoundCounters round;
    while (keep_running()) {
        if constexpr (is_context_switch_master) {
            if (!start_running()) {
                continue;
            }
        }
        while (next_round()) {
            end_round(round, false);
        }
    }
}

}  // namespace fabric_router
