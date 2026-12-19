// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compiled for its disassembly, never run (test_quasar_rocc_separator.cpp). Each
// seq_* function is one sequence of address generator helpers that AIHWE-6506 constrains; noinline keeps it a function
// of its own in the ELF, so the test can name it, and stops the sequences from merging. Inputs and outputs go through
// volatile globals so the compiler can neither fold the operands nor drop the results.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "internal/tt-2xx/quasar/overlay/addrgen_api.hpp"
#include "internal/tt-2xx/quasar/overlay/addrgen_state.h"
#include "internal/tt-2xx/quasar/overlay/cmdbuff_api.hpp"

using namespace overlay;

volatile uint64_t g_in;
volatile uint64_t g_out;
overlay::AddrgenPosition g_pos;

#define SEQ extern "C" __attribute__((noinline, used)) void

// (1) A value-returning instruction after another non-push address generator instruction, an entry or a call needs a
// separator before it.
SEQ seq_peek_src_then_peek_dest() {
    const uint64_t a = peek_src_addrgen_0();
    const uint64_t b = peek_dest_addrgen_0();
    g_out = a;
    g_out = b;
}
SEQ seq_pop_results_unused() {
    (void)pop_src_addrgen_0();
    (void)pop_dest_addrgen_0();
    (void)pop_src_addrgen_1(g_in);
    (void)pop_dest_addrgen_1(g_in);
}
SEQ seq_pop_both_then_pop_src() {
    (void)pop_both_addrgen_1(g_in, g_in);
    (void)pop_src_addrgen_1();
}
SEQ seq_peek_then_other_generator() {
    const uint64_t a = peek_src_addrgen_0();
    const uint64_t b = peek_src_addrgen_1();
    g_out = a + b;
}
SEQ seq_read_reg_back_to_back() {
    const uint64_t a =
        read_reg_addrgen<ADDRGEN_0>(TT_ROCC_ACCEL_TT_ROCC_CPU0_ADDRESS_GEN_R_SRC_INNER_ADDRESS_REG_OFFSET);
    const uint64_t b =
        read_reg_addrgen<ADDRGEN_0>(TT_ROCC_ACCEL_TT_ROCC_CPU0_ADDRESS_GEN_R_SRC_OUTER_ADDRESS_REG_OFFSET);
    const uint64_t c = read_reg_addrgen<ADDRGEN_1>(TT_ROCC_ACCEL_TT_ROCC_CPU0_ADDRESS_GEN_R_MISC_REG_OFFSET);
    g_out = a + b + c;
}
// A read, then a push: no separator needed between them; the push needs one before the return (3).
SEQ seq_peek_then_push_dest() {
    const uint64_t a = peek_dest_addrgen_0();
    push_dest_addrgen_0();
    g_out = a;
}
SEQ seq_pop_then_push_both() {
    (void)pop_both_addrgen_0(1, 1);
    push_both_addrgen_0();
}
SEQ seq_cmdbuf_read_then_push() {
    const uint64_t a = get_src_cmdbuf<CMDBUF_0>();
    push_src_addrgen_0();
    g_out = a;
}
// A position save (three register reads), then the generator used again: a separator before each read and before the
// pop.
SEQ seq_save_position_src_then_pop() {
    save_position_addrgen<ADDRGEN_0, Side::Src>(g_pos);
    (void)pop_src_addrgen_0();
}
SEQ seq_save_position_dest_then_restore() {
    save_position_addrgen<ADDRGEN_1, Side::Dest>(g_pos);
    const AddrgenProgram prog{
        .banking = {.endpoint_id_shift = 20, .size = 4},
        .inner_stride = g_in,
        .inner_end = g_in,
        .outer_stride = g_in,
        .outer_end = g_in,
    };
    restore_addrgen<ADDRGEN_1, Side::Dest>(prog, g_pos);
}
// Read-modify-write of MISC: each MISC read needs a separator before it; the write after it needs none.
SEQ seq_setup_banking() {
    const BankingConfig cfg{.endpoint_id_shift = static_cast<uint32_t>(g_in), .size = 4};
    setup_src_banking_addrgen_0(cfg);
    setup_dest_banking_addrgen_0(cfg);
    setup_banking_addrgen<ADDRGEN_1, Side::Src>(cfg);
    setup_banking_addrgen<ADDRGEN_1, Side::Dest>(cfg);
}

// A push, then an instruction to the same address generator.
SEQ seq_push_src_then_pop_src() {
    push_src_addrgen_0();
    g_out = pop_src_addrgen_0();
}
SEQ seq_push_dest_then_peek_dest() {
    push_dest_addrgen_1();
    g_out = peek_dest_addrgen_1();
}
SEQ seq_push_src_then_write_reg() {
    push_src_addrgen_0();
    setup_src_inner_loop_addrgen_0(g_in, g_in, 0);
}
SEQ seq_push_dest_then_reset_counters() {
    push_dest_addrgen_0();
    reset_counters_addrgen_0();
}
SEQ seq_push_both_then_pop_dest() {
    push_both_addrgen_1();
    g_out = pop_dest_addrgen_1();
}
SEQ seq_push_both_pop_x_then_push_src() {
    ttrocc_addrgen_push_both_pop_x<ADDRGEN_0>(g_in, g_in);
    push_src_addrgen_0();
}
SEQ seq_push_other_generator_between() {
    push_src_addrgen_0();
    push_src_addrgen_1();
    g_out = pop_src_addrgen_0();
}
// The loop form of a NoC transfer from generated addresses: push, issue, push again.
SEQ seq_push_both_issue_loop() {
    const uint64_t n = g_in;
    for (uint64_t i = 0; i < n; ++i) {
        push_both_addrgen_0();
        issue_cmdbuf_0();
    }
}
SEQ seq_push_src_issue_loop() {
    const uint64_t n = g_in;
    for (uint64_t i = 0; i < n; ++i) {
        push_src_addrgen_1();
        issue_cmdbuf_1();
    }
}
SEQ seq_peek_pop_loop() {
    const uint64_t n = g_in;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t a = peek_src_addrgen_0();
        const uint64_t b = peek_dest_addrgen_0();
        (void)pop_src_addrgen_0();
        (void)pop_dest_addrgen_0();
        g_out = a ^ b;
    }
}

// Every setup helper, back to back.
SEQ seq_setup_all() {
    const uint64_t v = g_in;
    const LoopConfig loop{.stride = v, .end = v, .start = 0};
    reset_addrgen_0();
    reset_addrgen_1();
    reset_counters_addrgen_1();
    setup_src_face_size_addrgen_0(v);
    setup_dest_face_size_addrgen_0(v);
    setup_src_base_start_addrgen_1(v);
    setup_dest_base_start_addrgen_1(v);
    setup_src_inner_loop_addrgen_0(loop);
    setup_src_outer_loop_addrgen_0(v, v, v);
    setup_src_outer_loop_addrgen_1(loop);
    setup_dest_inner_loop_addrgen_1(v, v, v);
    setup_dest_inner_loop_addrgen_0(loop);
    setup_dest_outer_loop_addrgen_0(v, v, v);
    setup_dest_outer_loop_addrgen_1(loop);
    setup_src_1D_stride_addrgen_0(v, loop);
    setup_dest_1D_stride_addrgen_1(v, loop);
    setup_src_2D_stride_addrgen_1(v, v, loop, loop);
    setup_dest_2D_stride_addrgen_0(v, v, loop, loop);
    setup_inner_loop_addrgen<ADDRGEN_0, Side::Dest>(v, v, v);
    setup_outer_loop_addrgen<ADDRGEN_1, Side::Src>(v, v, v);
    set_position_addrgen<ADDRGEN_0, Side::Src>(g_pos);
    set_bank_base_addrgen<ADDRGEN_1, Side::Dest>(static_cast<uint32_t>(v));
    g_out = pop_addrgen<ADDRGEN_1, Side::Dest>(v);
}

void kernel_main() {
    seq_peek_src_then_peek_dest();
    seq_pop_results_unused();
    seq_pop_both_then_pop_src();
    seq_peek_then_push_dest();
    seq_pop_then_push_both();
    seq_peek_then_other_generator();
    seq_cmdbuf_read_then_push();
    seq_read_reg_back_to_back();
    seq_save_position_src_then_pop();
    seq_save_position_dest_then_restore();
    seq_setup_banking();
    seq_push_src_then_pop_src();
    seq_push_dest_then_peek_dest();
    seq_push_src_then_write_reg();
    seq_push_dest_then_reset_counters();
    seq_push_both_then_pop_dest();
    seq_push_both_pop_x_then_push_src();
    seq_push_other_generator_between();
    seq_push_both_issue_loop();
    seq_push_src_issue_loop();
    seq_peek_pop_loop();
    seq_setup_all();
}
