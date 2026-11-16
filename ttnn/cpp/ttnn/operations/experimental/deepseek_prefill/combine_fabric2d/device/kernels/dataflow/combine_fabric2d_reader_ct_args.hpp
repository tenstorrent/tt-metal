// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The reader kernel's compile-time arguments. One field list: the host constructor takes what the program
// factory already has and derives every field from it, the kernel constructor reads the same fields back in
// the same order.
//
// Variable-length blocks follow the scalars, in this order:
//   [SCALAR_CT_ARGS ..)          schedule, `schedule_len` words
//   [schedule end ..)            own assignments, ASSIGNMENT_WORDS each
//   [assignments end ..)         forwarding chunk descriptors, CHUNK_WORDS each
//   [descriptors end ..)         the untilizers of this stream's group, UNT_PEER_WORDS each
//   [untilizers end ..)          TensorAccessorArgs, chained on by the program factory

#include "combine_fabric2d_kernel_interface.hpp"

#ifdef KERNEL_BUILD
#include "api/tensor/tensor_accessor_args.h"
#endif

namespace cmbf2d {

// Scalars packed before the variable-length blocks, i.e. the index the schedule starts at. Asserted against
// the field list below, so it cannot drift out of step with it.
constexpr uint32_t READER_SCALAR_CT_ARGS = 35;

struct ReaderCtArgs {
    uint32_t num_l1_slots;
    uint32_t token_size_bytes;
    uint32_t forwarding_metadata_size;
    uint32_t batch;
    uint32_t ring_addr;
    uint32_t filled_slot;
    uint32_t freed_slot;
    uint32_t fwd_pages_per_stream;
    uint32_t my_stream;
    uint32_t num_vcs = 0;  // Host construction derives this from the descriptor block.
    uint32_t nbr_chip_id;
    uint32_t num_assignments;
    uint32_t schedule_len;
    uint32_t num_routed_experts;
    uint32_t experts_per_chip;
    uint32_t my_expert_base;
    uint32_t num_experts_per_tok;
    uint32_t dispatch_group_size;
    uint32_t local_split_count;
    uint32_t my_dg_index;
    uint32_t control_addr;
    uint32_t meta_prefetch_cap;
    // Which way this stream walks the pages inside one run. Its destinations are taken furthest-first, and
    // for a clockwise stream that is descending dispatch-group index, hence descending page: matching the
    // pages to it turns the whole own-assignment phase into one continuous sweep of the expert's region.
    // Only untilized tokens are read in that order -- reading DRAM directly has no sequence to match.
    uint32_t walks_down;
    // The batch ring an untilizer stages tokens into. Same address on every untilizer core, so a row is
    // named by core and offset with nothing per-core to pass.
    uint32_t unt_ring_addr;
    uint32_t unt_ring_batches;
    uint32_t num_untilizers;
    // The counter this reader owns on each untilizer core, bumped once per batch it is done with.
    uint32_t unt_freed_slot;
    // Bumped by the upstream sender for every token it writes straight into this chip's output.
    uint32_t final_sem_addr;
    // The routed expert's split between its two passes; decides the order experts are walked in.
    uint32_t expert_threshold;
    // This ring's first row of global_expert_idx_table: one row per chip of the ring follows it.
    uint32_t expert_table_page_base;
    // Pages in the dispatched buffer. Runs are clamped to it, as dispatch dropped every token past it.
    uint32_t dispatch_capacity;
    // Pages per channel -- the ring each channel wraps in, and the window a writer may run ahead by.
    uint32_t vc_pages;
    // Our courier: the opposite direction's worker on THIS chip, whose sender points at the chip our
    // regions came from. We bump its per-channel queues and raise its done flag.
    uint32_t credit_outbox_noc_x;
    uint32_t credit_outbox_noc_y;
    uint32_t credit_done_addr;

#ifndef KERNEL_BUILD
    ReaderCtArgs(
        const op::CombineFabric2dParams& args,
        const op::CombineFabric2dInputs& tensor_args,
        const ttnn::MeshCoordinate& coord,
        const op::StreamPlacement& self,
        // The opposite direction's worker on THIS chip -- the courier for this reader's credits.
        const op::StreamPlacement& opposite,
        const std::vector<op::Assignment>& work,
        const op::L1Layout& l1,
        const op::KernelPlan& plan,
        const op::ReaderUntilizers& untilizers) :
        num_l1_slots(NUM_L1_SLOTS),
        token_size_bytes(op::token_size_bytes(tensor_args)),
        forwarding_metadata_size(FORWARDING_METADATA_SIZE),
        batch(BATCH),
        ring_addr(l1.ring),
        filled_slot(plan.ring_filled_slot),
        freed_slot(plan.ring_freed_slot),
        fwd_pages_per_stream(plan.pages_per_stream),
        // Our region of the forwarding buffer. (plane, direction) identifies the upstream sender uniquely
        // from the downstream chip's point of view, so the reader WRITES region q of the neighbour's buffer
        // and READS region q of its own — the same q, because every chip runs the same code. Doubles as
        // this stream's share of the same-chip run, which it copies after the fabric work.
        my_stream(plan.stream),
        nbr_chip_id(static_cast<uint32_t>(self.downstream_node.chip_id)),
        num_assignments(count_own_assignments(work)),
        schedule_len(static_cast<uint32_t>(work.size())),
        num_routed_experts(op::num_routed_experts(tensor_args)),
        experts_per_chip(args.experts_per_chip),
        my_expert_base(plan.my_expert_base),
        num_experts_per_tok(args.num_experts_per_tok),
        dispatch_group_size(op::ring_extent(args)),
        local_split_count(op::stream_count(args.num_links)),
        my_dg_index(op::my_dg_index(args, coord)),
        control_addr(l1.control),
        meta_prefetch_cap(META_PREFETCH),
        walks_down(op::dispatched_is_tiled(tensor_args) && op::stream_is_cw(plan.stream)),
        unt_ring_addr(untilizers.ring_addr),
        unt_ring_batches(UNT_RING_BATCHES),
        num_untilizers(static_cast<uint32_t>(untilizers.peers.size())),
        unt_freed_slot(untilizers.my_freed_slot),
        final_sem_addr(plan.final_arrived_addr),
        expert_threshold(args.hybrid_token_threshold),
        expert_table_page_base(plan.expert_table_page_base),
        dispatch_capacity(op::dispatch_capacity(tensor_args)),
        vc_pages(plan.vc_pages),
        credit_outbox_noc_x(static_cast<uint32_t>(opposite.worker_virtual.x)),
        credit_outbox_noc_y(static_cast<uint32_t>(opposite.worker_virtual.y)),
        credit_done_addr(plan.credit_done_addr) {
        // Schedule: the work order, relays tagged. An own entry carries its index into the table that
        // follows.
        uint32_t own_idx = 0;
        for (const auto& w : work) {
            blocks_.push_back(w.is_relay ? (SCHED_FWD | w.relay_chunk) : own_idx++);
        }
        for (const auto& w : work) {
            if (w.is_relay) {
                continue;
            }
            blocks_.push_back(w.dst_chip_id);
            blocks_.push_back(w.dst_dg_index);
            blocks_.push_back(w.split_idx);
            blocks_.push_back(w.split_count);
            blocks_.push_back(op::vc_for_own(w.distance, op::ring_extent(args)));
        }
        // Chunk descriptors for our own region of the forwarding buffer, in arrival order — which is the
        // order the upstream sender emits them, because both sides derive it from the same generator. They
        // are what lets the reader compute every chunk's length, and so its page range, with nothing
        // exchanged between the two chips. One set serves every local expert: the reader walks them again
        // per expert, which is the order the upstream sender emits them in too.
        const auto forwarding =
            op::forwarding_chunks(plan.stream, op::my_dg_index(args, coord), op::ring_extent(args), args.num_links);
        num_vcs = static_cast<uint32_t>(forwarding.size());
        for (const auto& c : forwarding) {
            c.append_to(blocks_);
        }
        // The untilizers of this stream's group, in the order that indexes their round-robin share of the
        // batches. Each carries the counter it owns on THIS core.
        for (const auto& u : untilizers.peers) {
            blocks_.push_back(u.noc.x);
            blocks_.push_back(u.noc.y);
            blocks_.push_back(u.counter_slot);
        }
        // Per channel: its three counters, and the channel a page moves into one hop on (VC_NONE when it
        // is delivered there instead, which is the class that drains the ring).
        for (uint32_t v = 0; v < num_vcs; v++) {
            blocks_.push_back(plan.vc_arrived_addr[v]);
            blocks_.push_back(plan.vc_freed_addr[v]);
            blocks_.push_back(plan.vc_outbox_addr[v]);
            blocks_.push_back(op::vc_after_hop(v, op::ring_extent(args)));
        }
    }

    std::vector<uint32_t> to_ct_word_arr() const {
        std::vector<uint32_t> word_arr{
            num_l1_slots,
            token_size_bytes,
            forwarding_metadata_size,
            batch,
            ring_addr,
            filled_slot,
            freed_slot,
            fwd_pages_per_stream,
            my_stream,
            num_vcs,
            nbr_chip_id,
            num_assignments,
            schedule_len,
            num_routed_experts,
            experts_per_chip,
            my_expert_base,
            num_experts_per_tok,
            dispatch_group_size,
            local_split_count,
            my_dg_index,
            control_addr,
            meta_prefetch_cap,
            walks_down,
            unt_ring_addr,
            unt_ring_batches,
            num_untilizers,
            unt_freed_slot,
            final_sem_addr,
            expert_threshold,
            expert_table_page_base,
            dispatch_capacity,
            vc_pages,
            credit_outbox_noc_x,
            credit_outbox_noc_y,
            credit_done_addr};
        word_arr.insert(word_arr.end(), blocks_.begin(), blocks_.end());
        return word_arr;
    }
#else
    constexpr ReaderCtArgs() :
        num_l1_slots(get_compile_time_arg_val(0)),
        token_size_bytes(get_compile_time_arg_val(1)),
        forwarding_metadata_size(get_compile_time_arg_val(2)),
        batch(get_compile_time_arg_val(3)),
        ring_addr(get_compile_time_arg_val(4)),
        filled_slot(get_compile_time_arg_val(5)),
        freed_slot(get_compile_time_arg_val(6)),
        fwd_pages_per_stream(get_compile_time_arg_val(7)),
        my_stream(get_compile_time_arg_val(8)),
        num_vcs(get_compile_time_arg_val(9)),
        nbr_chip_id(get_compile_time_arg_val(10)),
        num_assignments(get_compile_time_arg_val(11)),
        schedule_len(get_compile_time_arg_val(12)),
        num_routed_experts(get_compile_time_arg_val(13)),
        experts_per_chip(get_compile_time_arg_val(14)),
        my_expert_base(get_compile_time_arg_val(15)),
        num_experts_per_tok(get_compile_time_arg_val(16)),
        dispatch_group_size(get_compile_time_arg_val(17)),
        local_split_count(get_compile_time_arg_val(18)),
        my_dg_index(get_compile_time_arg_val(19)),
        control_addr(get_compile_time_arg_val(20)),
        meta_prefetch_cap(get_compile_time_arg_val(21)),
        walks_down(get_compile_time_arg_val(22)),
        unt_ring_addr(get_compile_time_arg_val(23)),
        unt_ring_batches(get_compile_time_arg_val(24)),
        num_untilizers(get_compile_time_arg_val(25)),
        unt_freed_slot(get_compile_time_arg_val(26)),
        final_sem_addr(get_compile_time_arg_val(27)),
        expert_threshold(get_compile_time_arg_val(28)),
        expert_table_page_base(get_compile_time_arg_val(29)),
        dispatch_capacity(get_compile_time_arg_val(30)),
        vc_pages(get_compile_time_arg_val(31)),
        credit_outbox_noc_x(get_compile_time_arg_val(32)),
        credit_outbox_noc_y(get_compile_time_arg_val(33)),
        credit_done_addr(get_compile_time_arg_val(34)) {}

    // The overlapped build gets program semaphores, because the routed expert's arena occupies the L1 the
    // standalone op places its ring counters in. The framework re-initialises those every launch; the
    // hand-placed set is this op's to zero.
#ifdef CMBF2D_OVERLAPPED
    volatile tt_l1_ptr uint32_t* filled_ptr() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(filled_slot));
    }
    volatile tt_l1_ptr uint32_t* freed_ptr() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(freed_slot));
    }
    uint32_t unt_produced_word(uint32_t peer_word) const { return get_semaphore(peer_word); }
    uint32_t unt_freed_addr_value() const { return get_semaphore(unt_freed_slot); }
    void reset_produced_counter(volatile tt_l1_ptr uint32_t*) const {}
#else
    volatile tt_l1_ptr uint32_t* filled_ptr() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(filled_slot);
    }
    volatile tt_l1_ptr uint32_t* freed_ptr() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freed_slot);
    }
    uint32_t unt_produced_word(uint32_t peer_word) const { return peer_word; }
    uint32_t unt_freed_addr_value() const { return unt_freed_slot; }
    void reset_produced_counter(volatile tt_l1_ptr uint32_t* p) const { noc_semaphore_set(p, 0); }
#endif

    static constexpr uint32_t schedule_base = READER_SCALAR_CT_ARGS;
    static constexpr uint32_t assignment_base = schedule_base + get_compile_time_arg_val(12);  // schedule_len
    static constexpr uint32_t forwarding_chunk_base =
        assignment_base + ASSIGNMENT_WORDS * get_compile_time_arg_val(11);  // num_assignments
    static constexpr uint32_t untilizer_base =
        forwarding_chunk_base + CHUNK_WORDS * get_compile_time_arg_val(9);  // num_vcs
    static constexpr uint32_t vc_base =
        untilizer_base + UNT_PEER_WORDS * get_compile_time_arg_val(25);                          // num_untilizers
    static constexpr uint32_t accessor_base = vc_base + VC_WORDS * get_compile_time_arg_val(9);  // num_vcs

    uint32_t vc_arrived_addr(uint32_t v) const { return kernel_compile_time_args[vc_base + v * VC_WORDS + 0]; }
    uint32_t vc_freed_addr(uint32_t v) const { return kernel_compile_time_args[vc_base + v * VC_WORDS + 1]; }
    uint32_t vc_outbox_addr(uint32_t v) const { return kernel_compile_time_args[vc_base + v * VC_WORDS + 2]; }
    uint32_t vc_next(uint32_t v) const { return kernel_compile_time_args[vc_base + v * VC_WORDS + 3]; }

    // One accessor per DRAM buffer the program factory chained on, in that order.
    static constexpr auto dram_in_args = TensorAccessorArgs<accessor_base>();
    static constexpr auto dram_out_args = TensorAccessorArgs<dram_in_args.next_compile_time_args_offset()>();
    static constexpr auto dram_fwd_args = TensorAccessorArgs<dram_out_args.next_compile_time_args_offset()>();
    static constexpr auto dram_meta_args = TensorAccessorArgs<dram_fwd_args.next_compile_time_args_offset()>();
    static constexpr auto dram_counts_args = TensorAccessorArgs<dram_meta_args.next_compile_time_args_offset()>();
    static constexpr auto dram_region_args = TensorAccessorArgs<dram_counts_args.next_compile_time_args_offset()>();
    static constexpr auto dram_expert_offsets_args =
        TensorAccessorArgs<dram_region_args.next_compile_time_args_offset()>();
#ifdef CMBF2D_OVERLAPPED
    static constexpr auto dram_expert_table_args =
        TensorAccessorArgs<dram_expert_offsets_args.next_compile_time_args_offset()>();
#endif
#endif

    constexpr uint32_t slot_stride() const { return token_size_bytes + forwarding_metadata_size; }

#ifndef KERNEL_BUILD
private:
    static uint32_t count_own_assignments(const std::vector<op::Assignment>& work) {
        uint32_t num_own = 0;
        for (const auto& w : work) {
            num_own += w.is_relay ? 0u : 1u;
        }
        return num_own;
    }

    std::vector<uint32_t> blocks_;  // schedule then assignments, appended after the scalars
#endif
};

#ifdef KERNEL_BUILD
// The scalars are read back by index, so the base the variable-length blocks start at IS the field count.
static_assert(
    sizeof(ReaderCtArgs) == READER_SCALAR_CT_ARGS * sizeof(uint32_t),
    "READER_SCALAR_CT_ARGS no longer matches the field list; the blocks after the scalars would be misread");
#endif

}  // namespace cmbf2d
