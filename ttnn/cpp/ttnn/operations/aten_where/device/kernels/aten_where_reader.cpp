// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_where reader (NCRISC / NoC0) — block operation `load_block`.
//
// Every operand is in one of three regimes (op_design.md "Regimes"), a CT mode per operand:
//   stream      (kind "none")                one page per output tile, page id = output page id.
//   broadcast   (batch / row / col / scalar) fetch once per block: each distinct operand tile of a block is read once,
//               into the first slot of its run (a batch tile whole; a row / col / scalar tile only its valid row /
//               column / element, never its padding: compute expands it over the tile in DEST, Perf 2), then copied
//               locally (raw) into the later slots of the run. The host's walk order puts the operand's reuse axis
//               innermost, so a run is consecutive slots ("same tile as the previous slot?").
//   element     (a one-element tensor, Perf 2: perf_experiments/elem_lreg) one 64-B page per core, read by the WRITER
//               on NoC1 (96+ cores reading one element on one DRAM bank on NoC0 queued block 0's stream reads behind
//               it); this kernel compiles it out.
//   number      (a Python number, Perf 1) no page at all: compute holds its DEST word in an SFPU register (RT arg of
//               the compute kernel); this kernel compiles it out.
//   split stream (MODE_STREAM_NOC1, Refinement 5) a stream operand the host moved onto NoC1: the writer kernel reads
//               and pushes it; this kernel compiles it out (no reserve, no read, no push).
//
// Per block of `extent` walk positions:
//   (1) the broadcast tiles' DRAM reads: a batch tile tagged BCAST_TRID; a row / col / scalar tile tagged with the
//       HEAD id of its slot's push group (head_trid, Perf 2: "Broadcast heads");
//   (2) every stream read, tagged per push group of `push_tiles` slots (catalog `trid_double_issue`);
//   (3) wait for BCAST_TRID only (the batch tiles);
//   (4) local copies of each batch tile into the later slots of its run, tagged with the slot's push-group id;
//   (5) per push group g: wait for g's head id, issue its row / col / scalar heads' run copies (each tagged with its
//       target slot's group id); wait for g's id, push g (compute and the writer start on the block's first tiles while
//       its later reads are still in flight). push_tiles == extent is the plain one-barrier-per-block batch.
//
// Broadcast heads (Perf 2, perf_experiments/bcast_head_path). A row / col / scalar head is waited on by its own group
// only (4 head ids, 11-14: the reader's push-group ids then wrap at 10 instead of 14, only in programs with such an
// operand), right before its group's wait, so group 0 never waits for the later groups' heads, and a head's run copies
// never wait behind a stream read. Measured (device ns, median of 3, when heads were still replicated here): colrow f32
// 6657 -> 5956; softmax col / row / scalar cells flat. Two rejected orders: tagging a head with its group's stream id
// (softmax col +5%; Perf 2 re-measured it without replication: nonaligned bf16 +3%, scalarrow +3%) and waiting for the
// heads before issuing any stream read (+9.5%). A batch tile keeps the BCAST_TRID path (moving it onto the group ids
// measured flat to +7%: its copies then wait behind the group's stream reads).
//
// Broadcast expansion (Perf 2, perf_experiments/compute_side_bcast): a row / col / scalar head is NOT replicated here.
// It used to be (RISC-V register stores of a seed + NoC self-copies, then a wait for them, per group before its push,
// on the chain before compute's first tile: colrow f32 reader_wait_push p50 / max 2.2 / 3.5 us, now 1.1 / 1.8); now
// compute's math thread expands every such slot in DEST (aten_where_select_sfpu.h bcast_expand), and this kernel only
// reads the valid part and copies the raw head into its run. Measured (device ns, median of 3): colrow f32 5358 ->
// 4403, nonaligned bf16 col 2630 -> 2476, scalarrow f32 3250 -> 2994; every other golden cell flat. Rejected: every
// slot reading its valid part from DRAM like a stream (no head, no run copies): row cond + number +9.5%, softmax col
// +2.8%. Raw tile pages are copied bit for bit: the CB format only tells the unpacker how to read them.
//
// Stage zones (MaybeDeviceZoneScope, PERMANENT; free when the profiler is off), one set per block, never per tile:
//   reader_reserve    begin_block's cb_reserve_back (back-pressure: compute / the writer have not freed the slots)
//   reader_issue      (1)-(2): every DRAM read issued (address generation + command-buffer writes)
//   reader_bcast_wait (3): wait for the batch reads (DRAM latency)
//   reader_copy_runs  (4): batch local copies issued
//   reader_wait_push  (5): per push group, wait for its heads, issue their run copies, wait for the group's reads to
//                     land (the read barrier), push

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_where_walk.hpp"

using namespace aten_where;

// Ablation hook (perf debugging only; aten_where_program_descriptor.py ATEN_WHERE_ABLATE): AW_ABLATE_READS=1 drops
// every read / copy payload and keeps every reserve, transaction-id barrier and push, so the CB handshake
// and trip counts are unchanged and the output is garbage.
#ifndef AW_ABLATE_READS
#define AW_ABLATE_READS 0
#endif

namespace {

constexpr bool ABLATE_READS = AW_ABLATE_READS != 0;

// Transaction ids: push group g of a block carries rd_trid(g) (aten_where_walk.hpp). Batch-tile reads carry BCAST_TRID,
// so the reader can wait for them alone while the block's stream reads stay in flight.
constexpr uint32_t BCAST_TRID = NOC_MAX_TRANSACTION_ID;

// Broadcast heads (Perf 2): a row / col / scalar head carries head_trid of its slot's push group, waited right before
// that group's run copies. Only a program with such an operand (CT args 9-11: the operand modes) gives up HEAD_TRIDS
// of the push-group ids; the reader's push group g then carries rd_trid(g). (The writer's NoC1 reads keep group_trid:
// each NoC counts its own ids.)
constexpr bool is_expanded(uint32_t mode) {  // row / col / scalar: only its valid part read, expanded by compute
    return mode == MODE_BCAST_ROW || mode == MODE_BCAST_COL || mode == MODE_BCAST_SCALAR;
}
constexpr uint32_t NUM_EXPANDED = (is_expanded(get_compile_time_arg_val(reader_ct::MODE_COND)) ? 1 : 0) +
                                  (is_expanded(get_compile_time_arg_val(reader_ct::MODE_A)) ? 1 : 0) +
                                  (is_expanded(get_compile_time_arg_val(reader_ct::MODE_B)) ? 1 : 0);
constexpr uint32_t HEAD_TRIDS = NUM_EXPANDED > 0 ? 4 : 0;
constexpr uint32_t RD_GROUP_TRIDS = GROUP_TRIDS - HEAD_TRIDS;
inline uint32_t rd_trid(uint32_t g) { return 1 + g % RD_GROUP_TRIDS; }
inline uint32_t head_trid(uint32_t g) { return 1 + RD_GROUP_TRIDS + g % (HEAD_TRIDS > 0 ? HEAD_TRIDS : 1); }

// A transaction-id barrier reads the NIU's per-id outstanding counter, which counts a read only once the command buffer
// has sent it: a barrier right behind the last issued read can pass before that read lands (measured: a heads-first
// order corrupted one-element tensors until this fence). Every barrier that may follow an issue directly waits for the
// read command buffer first.
FORCE_INLINE void issue_fence(Noc noc) {
    while (!noc_cmd_buf_ready(noc.get_noc_id(), read_cmd_buf)) {
    }
}

// Blackhole DRAM reads must start at a 64-B-aligned offset: sub-tile reads (a row's face row 0, a scalar's element
// (0,0)) are this long and start at offset 0 or a face boundary, into the same L1 offset.
constexpr uint32_t DRAM_ALIGN_BYTES = 64;
constexpr uint32_t FACE_ROWS = 16;

// Outstanding BCAST_TRID reads. The per-id counter tops out at NOC_MAX_TRANSACTION_ID_COUNT, so a batch that would pass
// it first waits for the ones in flight.
struct BcastReads {
    Noc noc;
    uint32_t pending = 0;
    void reserve(uint32_t n) {
        if (pending + n > NOC_MAX_TRANSACTION_ID_COUNT) {
            drain();
        }
        pending += n;
    }
    void drain() {
        if (pending != 0) {
            issue_fence(noc);
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, BCAST_TRID);
            pending = 0;
        }
    }
};

// The output's leading dims, coalesced by the host into NumLead digits (outermost first) over which every operand
// either varies or broadcasts. Operand x's leading-dim matrix index is m_x = sum(digit[d] * stride_x[d]) (stride 0
// where x broadcasts); it steps in lockstep with the walk's m, so no per-tile division runs on the RISC-V. CT table at
// CtBase: sizes[NumLead], stride_cond[NumLead], stride_a[NumLead], stride_b[NumLead]. RT at RtBase: digit[NumLead] of
// the core's first position, then m_cond, m_a, m_b.
template <uint32_t NumLead, uint32_t CtBase>
struct LeadMap {
    uint32_t digit[NumLead > 0 ? NumLead : 1];
    uint32_t mx[3];

    void init(uint32_t rt_base) {
        for (uint32_t d = 0; d < NumLead; ++d) {
            digit[d] = get_arg_val<uint32_t>(rt_base + d);
        }
        for (uint32_t x = 0; x < 3; ++x) {
            mx[x] = get_arg_val<uint32_t>(rt_base + NumLead + x);
        }
    }

    // m + 1 (wrapping to 0 after the last matrix, as the walk does).
    void advance() {
        for (uint32_t d = NumLead; d-- > 0;) {
            const uint32_t size = kernel_compile_time_args[CtBase + d];
            if (++digit[d] < size) {
                for (uint32_t x = 0; x < 3; ++x) {
                    mx[x] += kernel_compile_time_args[CtBase + (1 + x) * NumLead + d];
                }
                return;
            }
            digit[d] = 0;
            for (uint32_t x = 0; x < 3; ++x) {
                mx[x] -= (size - 1) * kernel_compile_time_args[CtBase + (1 + x) * NumLead + d];
            }
        }
    }
};

// The walk position plus every operand's leading-dim index.
template <uint32_t WalkOrder, uint32_t TensorMat, uint32_t TensorHt, uint32_t TensorWt, typename Lead>
struct Cursor {
    WalkOdometer<WalkOrder, TensorMat, TensorHt, TensorWt> pos;
    Lead lead;

    void advance() {
        if (pos.advance()) {
            lead.advance();
        }
    }

    // Page id of operand `Idx` (mode `Mode`, a stream or broadcast) at this position: its tile (m_x, h or 0, w or 0).
    template <uint32_t Mode, uint32_t Idx>
    uint32_t operand_page() const {
        if constexpr (Mode == MODE_STREAM) {
            return pos.page_id();
        } else {
            constexpr uint32_t ht = spans_h(Mode) ? TensorHt : 1;
            constexpr uint32_t wt = spans_w(Mode) ? TensorWt : 1;
            return (lead.mx[Idx] * ht + (spans_h(Mode) ? pos.h : 0)) * wt + (spans_w(Mode) ? pos.w : 0);
        }
    }
};

// One operand's part of every block operation; each method compiles to nothing for modes it does not apply to.
template <uint32_t Mode, uint32_t Idx, uint32_t Cb, uint32_t PageBytes, typename Accessor>
struct OperandReader {
    static constexpr uint32_t FaceBytes = PageBytes / 4;
    static constexpr bool stream = Mode == MODE_STREAM;
    static constexpr bool bcast = is_bcast(Mode);
    static constexpr bool expanded = is_expanded(Mode);  // row / col / scalar: valid part only, head ids
    // MODE_STREAM_NOC1 / MODE_ELEMENT: the writer produces this operand's CB (split reader / one-element read);
    // MODE_NUMBER: no CB. Every method here compiles to nothing for all three.
    static constexpr bool streaming = has_tile_stream(Mode) && Mode != MODE_STREAM_NOC1;
    static_assert(FaceBytes / FACE_ROWS <= DRAM_ALIGN_BYTES, "a face row must fit one aligned DRAM read");

    Accessor acc;
    uint32_t l1 = 0;  // the block's first slot

    void begin_block(uint32_t extent) {
        if constexpr (streaming) {
            cb_reserve_back(Cb, extent);
            l1 = get_write_ptr(Cb);
        }
    }

    // (1) DRAM reads of the block's distinct broadcast tiles, each into the first slot of its run: a batch tile on
    // BCAST_TRID, a row / col / scalar tile on the head id of its slot's push group.
    template <typename Cur>
    void issue_heads(Cur c, uint32_t extent, uint32_t push_tiles, BcastReads& reads) const {
        if constexpr (bcast && !ABLATE_READS) {
            uint32_t prev = UINT32_MAX;
            [[maybe_unused]] uint32_t trid = 0;
            for (uint32_t slot = 0; slot < extent; ++slot, c.advance()) {
                const uint32_t page = c.template operand_page<Mode, Idx>();
                if (page == prev) {
                    continue;
                }
                prev = page;
                const uint32_t dst = l1 + slot * PageBytes;
                if constexpr (expanded) {
                    const uint32_t slot_trid = head_trid(slot / push_tiles);
                    if (slot_trid != trid) {
                        trid = slot_trid;
                        dataflow_kernel_lib::set_read_trid(reads.noc, trid);
                    }
                }
                if constexpr (Mode == MODE_BCAST_BATCH) {
                    reads.reserve(1);
                    noc_async_read(acc.get_noc_addr(page), dst, PageBytes);
                } else if constexpr (Mode == MODE_BCAST_ROW) {  // face row 0 of faces 0 and 1
                    noc_async_read(acc.get_noc_addr(page), dst, DRAM_ALIGN_BYTES);
                    noc_async_read(acc.get_noc_addr(page, FaceBytes), dst + FaceBytes, DRAM_ALIGN_BYTES);
                } else if constexpr (Mode == MODE_BCAST_COL) {  // faces 0 and 2 (column 0 lives there)
                    noc_async_read(acc.get_noc_addr(page), dst, FaceBytes);
                    noc_async_read(acc.get_noc_addr(page, 2 * FaceBytes), dst + 2 * FaceBytes, FaceBytes);
                } else {  // scalar: element (0,0)
                    noc_async_read(acc.get_noc_addr(page), dst, DRAM_ALIGN_BYTES);
                }
            }
            if constexpr (expanded) {
                // the next operand's batch / one-element reads
                dataflow_kernel_lib::set_read_trid(reads.noc, BCAST_TRID);
            }
        }
    }

    // (2) this operand's stream read of slot `slot` (page = the output page id).
    void issue_stream(uint32_t page, uint32_t slot) const {
        if constexpr (stream && !ABLATE_READS) {
            noc_async_read(acc.get_noc_addr(page), l1 + slot * PageBytes, PageBytes);
        }
    }

    // (5) the run copies of every row / col / scalar head below `limit` (those have landed): the copy scan (cursor c at
    // slot `slot`, last page `prev`, its run's head `head`) runs on to the first head at or past `limit`. Each copy
    // carries its target slot's push-group id.
    template <typename Cur>
    void expanded_run_copies(
        Cur& c,
        uint32_t& slot,
        uint32_t& prev,
        uint32_t& head,
        uint32_t limit,
        uint32_t extent,
        uint32_t push_tiles,
        Noc noc) const {
        if constexpr (expanded && !ABLATE_READS) {
            uint32_t state = 0;  // source programmed into the stateful read registers (0: none)
            uint32_t trid = 0;
            for (; slot < extent; ++slot, c.advance()) {
                const uint32_t page = c.template operand_page<Mode, Idx>();
                const uint32_t dst = l1 + slot * PageBytes;
                if (page != prev) {
                    if (slot >= limit) {
                        break;  // this run's head lands with a later group
                    }
                    prev = page;
                    head = dst;
                    continue;
                }
                const uint32_t slot_trid = rd_trid(slot / push_tiles);
                if (slot_trid != trid) {
                    trid = slot_trid;
                    dataflow_kernel_lib::set_read_trid(noc, trid);
                }
                if (state != head) {
                    state = head;
                    dataflow_kernel_lib::set_read_state<PageBytes>(noc, head);
                }
                dataflow_kernel_lib::read_with_state<PageBytes>(noc, dst, head);
            }
        }
    }

    // (4) a batch run's first slot copied into the run's later slots, tagged with each slot's push-group id (row / col
    // / scalar runs: expanded_run_copies in (5)).
    template <typename Cur>
    void copy_runs(Cur c, uint32_t extent, uint32_t push_tiles, Noc noc) const {
        if constexpr (Mode == MODE_BCAST_BATCH && !ABLATE_READS) {
            uint32_t prev = UINT32_MAX;
            uint32_t head = 0;   // L1 address of the current run's first slot
            uint32_t state = 0;  // source programmed into the stateful read registers (0: none)
            uint32_t trid = 0;
            for (uint32_t slot = 0; slot < extent; ++slot, c.advance()) {
                const uint32_t page = c.template operand_page<Mode, Idx>();
                const uint32_t dst = l1 + slot * PageBytes;
                if (page != prev) {
                    prev = page;
                    head = dst;
                    continue;
                }
                const uint32_t slot_trid = rd_trid(slot / push_tiles);
                if (slot_trid != trid) {
                    trid = slot_trid;
                    dataflow_kernel_lib::set_read_trid(noc, trid);
                }
                if (state != head) {
                    state = head;
                    dataflow_kernel_lib::set_read_state<PageBytes>(noc, head);
                }
                dataflow_kernel_lib::read_with_state<PageBytes>(noc, dst, head);
            }
        }
    }

    // (5) hand over n more slots.
    void push(uint32_t n) const {
        if constexpr (streaming) {
            cb_push_back(Cb, n);
        }
    }
};

template <uint32_t Mode, uint32_t Idx, uint32_t Cb, uint32_t PageBytes, typename Accessor>
OperandReader<Mode, Idx, Cb, PageBytes, Accessor> make_operand(const Accessor& acc) {
    return {acc};
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_cond_tiles = get_compile_time_arg_val(reader_ct::CB_COND);
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(reader_ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(reader_ct::CB_B);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(reader_ct::BLOCK_TILES);
    constexpr uint32_t push_tiles = get_compile_time_arg_val(reader_ct::PUSH_TILES);
    constexpr uint32_t walk_order = get_compile_time_arg_val(reader_ct::WALK_ORDER);
    constexpr uint32_t tensor_mat = get_compile_time_arg_val(reader_ct::TENSOR_MAT);
    constexpr uint32_t tensor_ht = get_compile_time_arg_val(reader_ct::TENSOR_HT);
    constexpr uint32_t tensor_wt = get_compile_time_arg_val(reader_ct::TENSOR_WT);
    constexpr uint32_t mode_cond = get_compile_time_arg_val(reader_ct::MODE_COND);
    constexpr uint32_t mode_a = get_compile_time_arg_val(reader_ct::MODE_A);
    constexpr uint32_t mode_b = get_compile_time_arg_val(reader_ct::MODE_B);
    constexpr uint32_t cond_page_bytes = get_compile_time_arg_val(reader_ct::COND_PAGE_BYTES);
    constexpr uint32_t value_page_bytes = get_compile_time_arg_val(reader_ct::VALUE_PAGE_BYTES);
    constexpr uint32_t num_lead = get_compile_time_arg_val(reader_ct::NUM_LEAD);
    // num_lead sizes, then num_lead strides per operand (cond, a, b)
    constexpr uint32_t lead_ct_base = reader_ct::LEAD_TABLE;
    constexpr auto cond_args = TensorAccessorArgs<lead_ct_base + 4 * num_lead>();
    [[maybe_unused]] constexpr auto a_args = TensorAccessorArgs<cond_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    static_assert(!is_number(mode_cond), "cond is always a tensor");
    static_assert(push_tiles >= 1 && push_tiles <= block_tiles, "push_tiles must be in [1, block_tiles]");
    static_assert(
        group_reads_per_tile<mode_cond, mode_a, mode_b>() * push_tiles <= NOC_MAX_TRANSACTION_ID_COUNT,
        "a push group's reads exceed the per-trid counter");
    // Head ids: every HEAD_TRIDS-th group shares one; at most 2 reads per head (row / col), one head per slot and
    // operand.
    static_assert(
        HEAD_TRIDS == 0 || ((block_tiles / push_tiles + HEAD_TRIDS) / HEAD_TRIDS) * push_tiles * 2 * NUM_EXPANDED <=
                               NOC_MAX_TRANSACTION_ID_COUNT,
        "a head id's reads exceed the per-trid counter");

    const uint32_t cond_addr = get_arg_val<uint32_t>(reader_rt::COND_ADDR);
    const uint32_t a_addr = get_arg_val<uint32_t>(reader_rt::A_ADDR);
    const uint32_t b_addr = get_arg_val<uint32_t>(reader_rt::B_ADDR);
    using Lead = LeadMap<num_lead, lead_ct_base>;
    using Cur = Cursor<walk_order, tensor_mat, tensor_ht, tensor_wt, Lead>;
    Cur pos{
        {get_arg_val<uint32_t>(reader_rt::M), get_arg_val<uint32_t>(reader_rt::H), get_arg_val<uint32_t>(reader_rt::W)},
        {}};
    const uint32_t core_tiles = get_arg_val<uint32_t>(reader_rt::CORE_TILES);
    // bank-stagger rotation of the stream issue order (0: none)
    const uint32_t issue_rot = get_arg_val<uint32_t>(reader_rt::ISSUE_ROT);
    pos.lead.init(reader_rt::LEAD_DIGITS);

    const Noc noc;
    auto cond_op = make_operand<mode_cond, 0, cb_cond_tiles, cond_page_bytes>(
        TensorAccessor(cond_args, cond_addr, cond_page_bytes));
    auto a_op = make_operand<mode_a, 1, cb_a_tiles, value_page_bytes>(TensorAccessor(a_args, a_addr, value_page_bytes));
    auto b_op = make_operand<mode_b, 2, cb_b_tiles, value_page_bytes>(TensorAccessor(b_args, b_addr, value_page_bytes));
    BcastReads bcast{noc};

    const uint32_t blocks = num_blocks(core_tiles, block_tiles);
    for (uint32_t block_idx = 0; block_idx < blocks; ++block_idx) {
        const uint32_t extent = block_extent(block_idx, blocks, core_tiles, block_tiles);
        const Cur block_start = pos;

        {
            MaybeDeviceZoneScope("reader_reserve");
            cond_op.begin_block(extent);
            a_op.begin_block(extent);
            b_op.begin_block(extent);
        }

        {
            MaybeDeviceZoneScope("reader_issue");
            // (1) broadcast tiles first: their run copies are the only work that waits on DRAM data before the push.
            dataflow_kernel_lib::set_read_trid(noc, BCAST_TRID);
            cond_op.issue_heads(block_start, extent, push_tiles, bcast);
            a_op.issue_heads(block_start, extent, push_tiles, bcast);
            b_op.issue_heads(block_start, extent, push_tiles, bcast);

            // (2) every stream read of the block, one transaction id per push group. Bank stagger: the slots are issued
            // from `r` to the end, then from 0 to `r` (same reads, same L1 slots).
            const uint32_t r = issue_rot % extent;
            auto issue = [&](Cur& p, uint32_t slot_begin, uint32_t slot_end) {
                uint32_t trid = 0;
                for (uint32_t slot = slot_begin; slot < slot_end; ++slot) {
                    const uint32_t slot_trid = rd_trid(slot / push_tiles);
                    if (slot_trid != trid) {
                        trid = slot_trid;
                        dataflow_kernel_lib::set_read_trid(noc, trid);
                    }
                    const uint32_t page = p.pos.page_id();
                    cond_op.issue_stream(page, slot);
                    a_op.issue_stream(page, slot);
                    b_op.issue_stream(page, slot);
                    p.advance();
                }
            };
            Cur rotated = block_start;
            for (uint32_t i = 0; i < r; ++i) {
                rotated.advance();
            }
            issue(rotated, r, extent);  // leaves `rotated` at the next block's first position
            Cur head_part = block_start;
            issue(head_part, 0, r);
            pos = rotated;
        }

        {
            MaybeDeviceZoneScope("reader_bcast_wait");
            // (3) the batch tiles (only they).
            bcast.drain();
        }

        {
            MaybeDeviceZoneScope("reader_copy_runs");
            // (4) local copies into the later slots of each batch run.
            cond_op.copy_runs(block_start, extent, push_tiles, noc);
            a_op.copy_runs(block_start, extent, push_tiles, noc);
            b_op.copy_runs(block_start, extent, push_tiles, noc);
        }

        {
            MaybeDeviceZoneScope("reader_wait_push");
            // (5) hand each group over as soon as its own reads have landed; first wait for its row / col / scalar
            // heads alone and issue their runs' copies (a copy into g carries g's id: the group wait covers it).
            [[maybe_unused]] Cur cp[3] = {block_start, block_start, block_start};
            [[maybe_unused]] uint32_t cp_slot[3] = {0, 0, 0};
            [[maybe_unused]] uint32_t cp_prev[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
            [[maybe_unused]] uint32_t cp_head[3] = {0, 0, 0};
            for (uint32_t t0 = 0, g = 0; t0 < extent; t0 += push_tiles, ++g) {
                const uint32_t n = (extent - t0) < push_tiles ? (extent - t0) : push_tiles;
                if constexpr (NUM_EXPANDED > 0) {
                    issue_fence(noc);  // a block whose reader issues no stream read after its heads
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, head_trid(g));
                    const uint32_t limit = t0 + n;
                    cond_op.expanded_run_copies(
                        cp[0], cp_slot[0], cp_prev[0], cp_head[0], limit, extent, push_tiles, noc);
                    a_op.expanded_run_copies(cp[1], cp_slot[1], cp_prev[1], cp_head[1], limit, extent, push_tiles, noc);
                    b_op.expanded_run_copies(cp[2], cp_slot[2], cp_prev[2], cp_head[2], limit, extent, push_tiles, noc);
                }
                issue_fence(noc);  // every path: a batch run copy or a stream read may be the last thing issued
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, rd_trid(g));
                cond_op.push(n);
                a_op.push(n);
                b_op.push(n);
            }
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
