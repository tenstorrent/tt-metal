// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d weight reader: loads the cluster's resident weight slice and its bias row.
//
// One hart fills the cluster's resident slices, once per program: the bias row of N group n's N_b channel tiles
// (cb_bias) and the K_t x N_b weight slice (cb_weight, k-major: entry k * N_b + j is weight tile (k, n0 + j); with
// the K split, tiles k >= k_lo in cb_weight_hi, entry (k - k_lo) * N_b + j). Both rings are ALL on the compute side:
// every NEO of the cluster sees every tile, waits for the slice once and indexes it for each of its units. The weight
// is a separate kernel so that the gather starts at once and the slice's DRAM read runs under the first unit's gather
// and tilize.
//
// Implicit sync: one tagged read per ring entry; the DM0 interrupt handler posts the credits.
//
// WMC (CONV2D_WMC): the g_m clusters of an N group hold the same slice. The slice is cut into S =
// clamp(ceil(slice / kWmcShareTiles), 1, g_m) shares; injector i (S members, evenly spaced) reads share i from DRAM
// into its own ring slots (kWmcDramReaders injectors at a time, see below), and the shares go down the injectors
// in order (the wave): injector i multicasts its share into the same slots of each rectangle of the group (a row-major
// run of the grid: at most 3), one rectangle after another, once injector i - 1 is done there (wmc_tok<r>). Behind each
// share, on the same path (the data multicast is linked to it), a relayed value i + 1 lands in the rectangle's
// wmc_landed, so every member sees the shares land in K order and pushes the rings share by share; the compute starts
// unit 0's product as they land (CONV2D_WMC_PROGRESSIVE). wmc_ready: every member has reserved its rings (only
// injector 0 waits for it; later sends follow through the hand-overs). Explicit sync on every ring of this kernel.
// Multicasts and semaphore writes carry no transaction id and reuse the sticky tag, which this kernel sets to the user
// id before its first transfer and hands back as 0 at exit.
//
// The bias (CONV2D_WMC_BIAS): ONE member of the group reads its N_b bias tiles from DRAM (wmc_bias_inj: a member that
// injects no share, the last injector where every member injects one) and multicasts them into the same cb_bias slots
// of the group's rectangles, a flag relayed behind them (wmc_bias); every other member pushes its bias when the flag
// is up. The bias then crosses DRAM once a group, instead of g_m x N_b tiles on the part's DRAM ahead of the one read
// the wave waits for, and it still lands long before the slice, so unit 0's bias preload stays hidden under the wave
// (the wave itself does not carry the bias: it would land with share 0 and expose the preload). A member outside the
// rectangles (the pull) reads its own. Only where Plan::wmc_bias_inject says so: the members' own reads would be
// kWmcBiasInjectMinTiles tiles or more on the part's DRAM, and the plan is not bound by it. In a smaller group
// every member (and every pad) first reads its bias from DRAM itself, with a barrier of its own, and only then
// reserves its weight rings and counts itself ready: that is the faster way there.
//
// Raw NoC multicast + semaphores, ttnn.Mcast bypassed (capability): its channel is one sender, or a rotation of
// senders that requires every receiver group to be a rectangle, with a handshake every round; it has no ordered
// hand-over of a rectangle between members, no per-rectangle sender schedule and no landing count. The wave needs all
// three: several members multicasting into one rectangle at once share its rate, so each rectangle is fed by one
// member at a time, and the landing count is what lets the compute start unit 0 on the first shares. A multicast
// atomic increment is not used (the simulator does not implement it: rocc_cmdbuf_issue_trans atomic), hence
// unicast `up`s and relayed semaphore writes.
//
// A member outside the wave's rectangles (CONV2D_WMC_SELF, Plan::wmc_self_tail) does not read the slice from DRAM
// itself (one hart alone would finish long after the wave's members): it pulls each share from the nearest wave member
// once injector q has counted it there (a unicast increment of its wmc_landed after q's multicast landed).
// The injectors' DRAM reads go kWmcDramReaders at a time in rank order (CONV2D_WMC_DCHAIN, wmc_dgo): with all of
// them at once the part's DRAM is shared by all, share 0 is read last among equals and the wave starts late.
//
// The PIPE wave (CONV2D_WMC_PIPE: the host builds it into the plans of Plan::wmc_pipe): the wave's DRAM reads
// under its multicasts. In the wave above a member finishes its set-up (its own bias read and its barrier among it)
// before its share's first read is issued, and the shares that are read at once land together, when the part's DRAM
// has delivered all of them; then an injector in a group's second rectangle waits for the share before its own to
// land AT ITSELF before it sends into the first rectangle, which idles a whole multicast per such injector. Here:
//   - an injector whose turn on DRAM is the first issues its share's reads before anything else it sets up (the rings
//     reserved, then the reads); the bias read, `ready`, the arguments and the semaphores follow while the share
//     lands. No member waits for its bias: it is pushed when it has landed.
//   - the injectors of a group read wmc_dram_readers at a time (Plan::wmc_dram_readers: the harts that saturate the
//     part's DRAM, dealt over the N groups; a group of no more shares reads them all at once), the turn handed on
//     when a share's last read is ISSUED (wmc_dgo): the first shares land at a hart's full rate, the later ones are
//     read under the first multicasts.
//   - after its set-up a member runs ONE loop of polls (step 5): its turn on DRAM, its share's landing, its sends (a
//     rectangle as soon as the injector before it is done there, wherever this member sits), its bias and its pushes
//     in K order as the shares land. Nothing it does waits behind something else it does; a chained injector's issue
//     looks every 16 reads whether a share has landed here meanwhile (its cluster's unit 0 runs on the shares before
//     its own).
// Not done: the stateful read path for the share (no faster for whole tile pages); the share issued a few reads per
// round of the polls (the polls slow the reads between them down); the whole set-up ahead of the share's issue (every
// share is that much later); the own bias issued only once the share has landed (its landing is then seen behind this
// hart's own multicasts, which carry the same transaction id).
// Raw NoC, beyond the multicasts and semaphores above: the polls are Semaphore::value(), Noc::is_read_trid_flushed
// and ncrisc_noc_nonposted_writes_flushed, the condition noc.async_write_barrier() waits for (the Noc class has no
// non-blocking form of it); ttnn.Mcast has no hand-over between senders to poll at all.
//
// The slice by subblock (CONV2D_WMC_SUB: the host builds it into the wave plans whose unit has several subblocks,
// wmc_sub_major, conv2d_codegen_plan.cpp): the slice N-subblock-major. Slot e of the slice is weight tile
// (k, n0 + s * N_sub + d): in its ring, subblock s's K x N_sub tiles together, K-major inside it (slice_page below).
// Only which DRAM page goes to which slot differs from the K-major slice: the prepared tensor in DRAM, the shares
// (runs of slots), the multicasts and the pull are the same. The slice then lands subblock by subblock, and the
// compute runs unit 0's subblocks as it lands instead of waiting for all of it (conv2d_compute.cpp, wait_slice).
//
// The order of the slice's slots (CONV2D_WSLOT: the host builds it into the plans that lay their slice out otherwise
// than K-major, NEO_CHANNELS and KSPLIT): the prepared weight in DRAM is the same, only where each of its tiles lies in
// cb_weight differs. The slots are cut into GROUPS of k_tiles x wslot_group_tiles: group s holds, K-major, for each K
// tile wslot_group_tiles channel tiles in runs of wslot_run_tiles, run t at column t * wslot_run_pitch + s *
// wslot_run_tiles (slot_page below). NEO_CHANNELS: a group is a pass group (every NEO's N_sub channel tiles of pass s:
// run t is NEO t's, pitch N_neo), so the wave's first shares hold everything the cluster's first passes need.
// (wslot_group_tiles = wslot_run_tiles = N_b is the K-major order; = N_sub a subblock-major one.) The shares, the
// multicasts and the pushes are in slot order. Built into every path of the wave; a plan without the wave reads
// K-major.
//
// The head-first wave (CONV2D_WMC_HEAD: the host builds it into the plans whose head_wave says so, e.g.
// padgrid_head_wave; a group of ONE rectangle, the slice in one ring, every member in the wave). The first
// product of such a plan (PADGRID's) waits for the cluster's band, the group's bias and the wave's first share, so
// this wave brings its first share forward. A share's delivery has a fixed part and a part per tile, so the size of
// the shares trades the arrival of the first one against the wave's end. Here:
//   - the shares are kHeadShareTiles tiles (conv2d_codegen_plan.cpp: a size at which the stream keeps pace with the
//     products), read kHeadReadersPart at a time over the part (a chained injector issues under the wave's own
//     multicasts into its cluster, slower than a free hart), and share 0 is half a share (Plan::head_rows);
//   - the group's bias is read once, by a member whose hart is free at the head, before anything else that member
//     sets up, and multicast with a flag behind it; injector 0 sends its share once it has pushed that bias, and a
//     chained injector looks for the bias during its issue too;
//   - every share has a landing word of its own, a semaphore (wmc_w<j>: host-zeroed at the program's start, so
//     nothing is zeroed here): share j's END in slice tiles is multicast behind its data on the same path into word
//     j, and a member pushes the shares STRICTLY in K order, share j only once word j is set (its own share once its
//     DRAM reads have landed). No member ever pushes a tile that has not landed, whatever order the shares arrive
//     in, and a member pushes what has landed without knowing the split (the compute waits for the slice K tile-row
//     by K tile-row: conv2d_padgrid_compute.cpp);
//   - there is no token between the injectors: injector i >= 1 sends once shares 0 .. i - 1 have landed at ITSELF
//     (the words it polls anyway), so the next multicast is issued as the previous one's data arrives, not after its
//     acknowledgements, a token's trip and a poll (one landing word a member, as in the waves above, would let a
//     share be sent only once the one before it has landed everywhere);
//   - no member tells injector 0 that it has reserved its rings (the waves above: wmc_ready). Nothing needs the
//     count: a ring's slots are the same L1 block on every member from the program's start, and the landing words
//     and the bias flag are semaphores the host zeroes before any kernel runs. With it, the last member to report
//     would be the other injector of the first turn on DRAM, after it has issued its whole share, and share 0 would
//     leave behind that issue;
//   - a member's place in the wave comes in two packed words (wmc_head, wmc_rc<r>) and a first injector issues its
//     share before the bias ring, the semaphores and the rectangles are set up: code a hart runs for the first time
//     is slow (its instruction cache is small), and what injector 0 runs before its share is sent delays the whole
//     call.
// Not done: two shares in flight at once (concurrent multicasts into one rectangle slow each other down); a share
// sent as linked sub-shares (a multicast's fixed part is per transaction); the landing words in an extra ring entry
// zeroed by the hart (uncached stores ahead of the first share); the bias's reads on a transaction id of their own
// (the ids are a cluster's: id 1 is the band reader's).
// A slice laid out by groups (CONV2D_WSLOT) goes down this wave too: only which DRAM page a slot's read names differs
// (slot_page's stepping, as in the PIPE wave); the shares, the landing words and the pushes are in slot order.
// A NEO_CHANNELS plan's shares are neo_channels_head_ramp's (every share read from DRAM at once, each the largest that
// has landed when the stream reaches it: a hart supplies tiles from DRAM more slowly than a multicast delivers them, so
// the supply binds, not the stream), and its NEOs wait for the slice K tile by K tile (conv2d_neo_channels_compute.cpp,
// CONV2D_NEO_CHANNELS_ROWWAIT). A PLANES plan of one channel tile a unit ramps its first shares up too
// (kPlanesHeadRamp, conv2d_codegen_plan.cpp).
//
// The bias's rows alone from DRAM (CONV2D_WMC_BIAS_ROWS, the head-first wave). Of a prepared bias tile only row 0 is
// real, and the NEOs' bias broadcast uses that row alone: the first row of the tile's first two faces,
// 2 x 16 values of the tile's 1,024. Injector 0 holds share 0 until the bias has landed at itself, and the group's
// N_b whole pages come at a DRAM stream's rate. So the bias injector reads, of each tile, only the bytes from its
// start through row 0 of its second face (544 B of a bf16 tile's 2,048), ONE read a tile on the stateful one-packet
// read path (the command buffer keeps the DRAM bank's node and the length), straight into the same bytes of its own
// ring slot. The multicast of the ring, the flag behind it and every other member are the same as with whole pages;
// the bytes of a slot that were not read are never used.
// The host builds it in where the bias, read whole, would hold share 0 back (head_bias_rows); in every
// other plan the bias does not delay the first product, and its whole pages are read.
// Not done: two reads of a face row a tile, 64 B a tile (slower than the one read); whole pages on the stateful path
// (the DRAM stream's rate binds, not the issue); injector 0 not waiting for the bias (not faster on every call); the
// bias off the stream altogether, every computing member reading its own rows from DRAM, with no injector, no
// multicast and no flag (the part's DRAM binds the wave's head, and the members' requests queue there ahead of the
// shares' pages); the rows multicast as a compact block and copied to their cells by every member with loopback
// reads (the copies run on every member's NoC interface under share 0's multicast).
// What would take the unused bytes off the stream is a bias ring whose tile pitch is the rows' own (the unpacker's
// pitch is the tile's, so the ring's 2,048 B a channel tile are the stream's).
// Raw NoC for the rows (bypassed: noc.async_read<TXN_ID> through the accessor, which names a page and takes the hart
// longer to issue than a read on the stateful path).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#ifdef CONV2D_WMC
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#endif

void kernel_main() {
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);  // tiles per weight tile-row (page stride)
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t k_tiles = get_arg(args::k_tiles);
    const uint32_t col_start = get_arg(args::col_start);  // this cluster's first channel tile (N group n)
#ifdef CONV2D_WSLOT
#if defined(CONV2D_SPLIT_W) || !defined(CONV2D_WMC)
    static_assert(false, "a slice laid out by groups (CONV2D_WSLOT) is in one ring and delivered by the wave");
#endif
    constexpr uint32_t ws_group = get_arg(args::wslot_group_tiles);  // channel tiles a K tile of one group
    constexpr uint32_t ws_run = get_arg(args::wslot_run_tiles);      // consecutive channel tiles of a run
    constexpr uint32_t ws_pitch = get_arg(args::wslot_run_pitch);    // columns from one run of a group to the next
    static_assert(ws_group % ws_run == 0 && N_b % ws_group == 0, "a group is whole runs, the slice whole groups");
    // The weight page of slot e (see the head comment): group s, K tile k, run t, tile d of the run.
#ifdef CONV2D_KSPLIT
    // KSPLIT: K group k's slice is the weight's K tiles [ks_k0, ks_k0 + k_tiles), all its channel tiles, its groups
    // (one an owner's block of ws_run channel tiles) in the order its passes take them: group s is block
    // (s + ks_rot) mod ks_groups (the other K groups' blocks first, its own last).
    constexpr uint32_t ks_groups = get_arg(args::ks_groups);
    const uint32_t ks_k0 = get_arg(args::ks_k0);
    const uint32_t ks_rot = get_arg(args::ks_rot);
#endif
    auto slot_page = [&](uint32_t e) __attribute__((always_inline)) {
        const uint32_t s = e / (k_tiles * ws_group);
        const uint32_t r = e - s * (k_tiles * ws_group);
        const uint32_t k = r / ws_group;
        const uint32_t j = r - k * ws_group;
        const uint32_t t = j / ws_run;
#ifdef CONV2D_KSPLIT
        const uint32_t sr = (s + ks_rot) % ks_groups;
        return (ks_k0 + k) * n_tiles + col_start + t * ws_pitch + sr * ws_run + (j - t * ws_run);
#else
        return k * n_tiles + col_start + t * ws_pitch + s * ws_run + (j - t * ws_run);
#endif
    };
    // The loops over slots [begin, end) below step the pages: the next page inside a run, the next run of the K tile
    // ws_pitch columns on, slot_page only once a K tile of a group (CONV2D_WSLOT_ROW opens the K tile's loop over e,
    // CONV2D_WSLOT_NEXT steps `page`). The hart issues a share's reads back to back, and what it computes between two
    // reads delays the whole wave: slot_page's divisions for every slot would slow every read down.
#define CONV2D_WSLOT_ROW(e, end)                                  \
    uint32_t page = slot_page(e);                                 \
    const uint32_t row_stop = e + (ws_group - e % ws_group);      \
    const uint32_t row_end = row_stop < (end) ? row_stop : (end); \
    uint32_t run_left = ws_run - e % ws_run;                      \
    for (; e < row_end; ++e)
#define CONV2D_WSLOT_NEXT()            \
    if (--run_left != 0) {             \
        ++page;                        \
    } else {                           \
        run_left = ws_run;             \
        page += ws_pitch - ws_run + 1; \
    }
#endif

#ifdef CONV2D_WMC_SUB
#ifdef CONV2D_WSLOT
    static_assert(
        false, "one order of the slice's slots a plan: by subblock (CONV2D_WMC_SUB) or by groups (CONV2D_WSLOT)");
#endif
    // The slice by subblock: the DRAM page of slot e of the slice (cb_weight's kw_lo_tiles K tiles, then
    // cb_weight_hi's), the slice N-subblock-major in each ring: slot (s * K + k) * N_sub + d of a ring of K K tiles is
    // weight tile (k, n0 + s * N_sub + d).
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    const auto slice_page = [=](uint32_t e) __attribute__((always_inline)) {
        constexpr uint32_t kw_lo = get_arg(args::kw_lo_tiles);
        uint32_t k0 = 0, kn = kw_lo;  // the ring's K tiles: [k0, k0 + kn)
#ifdef CONV2D_SPLIT_W
        if (e >= kw_lo * N_b) {
            e -= kw_lo * N_b;
            k0 = kw_lo;
            kn = k_tiles - kw_lo;
        }
#endif
        const uint32_t s = e / (kn * N_sub);
        e -= s * kn * N_sub;
        const uint32_t k = e / N_sub;
        return (k0 + k) * n_tiles + col_start + s * N_sub + (e - k * N_sub);
    };
#endif
    Noc noc;
#ifdef CONV2D_WMC_BANK_READS
#if !defined(CONV2D_WMC_PIPE) || defined(CONV2D_WSLOT)
    static_assert(
        false, "a share's reads bank by bank (CONV2D_WMC_BANK_READS): the PIPE wave, the slice not by groups");
#endif
    // A share's reads on the stateful one-packet path, whole tiles: slots [begin, end) of the slice, slot e's page
    // page_of(e) to the L1 address at_of(e). The hart issues a read on this path sooner than one through the accessor.
    // Per DRAM bank the command buffer keeps the bank's node and the length, so the reads go bank by bank (a bank
    // holds every `banks`-th page, `pitch` bytes apart), from bank `lead` on: a reader keeps one bank busy at a time,
    // so the host asks for this path only where the readers at once are few (Plan::wmc_bank_reads), and each starts
    // on a bank of its own.
    auto read_slots =
        [&](const auto& acc, uint32_t begin, uint32_t end, uint32_t bytes, uint32_t lead, auto page_of, auto at_of)
            __attribute__((always_inline)) {
                const uint32_t banks = acc.contiguous_page_stride();
                const uint32_t pitch = acc.get_aligned_page_size();
                const bool pow2 = (banks & (banks - 1)) == 0;
                const uint32_t shift = __builtin_ctz(banks);
                const CoreLocalMem<uint8_t> l1(uintptr_t{0});  // a read lands at its absolute L1 address
                for (uint32_t i = 0; i < banks; ++i) {
                    const uint32_t bank = (lead + i) % banks;
                    bool open = false;
                    uint64_t first = 0;  // the bank's page 0, as the pages found in it place it
                    for (uint32_t e = begin; e < end; ++e) {
                        const uint32_t page = page_of(e);
                        const uint32_t index = pow2 ? page >> shift : page / banks;
                        if (page - index * banks != bank) {
                            continue;
                        }
                        if (!open) {
                            const uint64_t src = acc.get_noc_addr(page);
                            noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                                PrecomposedUnicastEndpoint{}, bytes, {.noc_addr = src}, NocOptVals{.trid = 0});
                            first = src - static_cast<uint64_t>(index) * pitch;
                            open = true;
                        }
                        noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                            PrecomposedUnicastEndpoint{},
                            l1,
                            bytes,
                            {.noc_addr = first + static_cast<uint64_t>(index) * pitch},
                            {.offset_bytes = at_of(e)});
                    }
                }
            };
#endif
#if defined(CONV2D_WMC) && defined(CONV2D_WMC_HEAD)
    // ---- The head-first wave: see the head comment. ----
#if defined(CONV2D_SPLIT_W) || defined(CONV2D_WMC_SUB) || defined(CONV2D_WMC_SELF)
    static_assert(false, "the head-first wave (CONV2D_WMC_HEAD): a slice in one ring, every member in the wave");
#endif
#if defined(CONV2D_HAS_BIAS) && !defined(CONV2D_WMC_BIAS)
    static_assert(false, "the head-first wave (CONV2D_WMC_HEAD): the group's bias by its bias injector");
#endif
    constexpr NocOptVals user_txn = {.trid = 0};
    // Untagged transfers (the multicasts, the semaphore increments) take the sticky tag: make it the user id.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
    constexpr uint32_t t_all = k_tiles * N_b;  // tiles of the slice
    static_assert(t_all < 1024, "the slice's tiles in ten bits of wmc_head");
    // The member's place in the wave comes in two packed words (every runtime argument read costs the hart time, and
    // what the first injector runs before its share is sent delays the whole wave):
    //   wmc_head  its share's tiles [begin, end) of the slice (bits 0-9, 10-19; begin = end: no share), bit 20 its
    //             turn on DRAM is the first, bit 21 it is the group's bias injector, bits 22-26 its rank among the
    //             injectors, bit 27 it is the last injector
    //   wmc_rc<r> rectangle r in NoC coordinates (sx 0-5, sy 6-11, ex 12-17, ey 18-23) and its destinations without
    //             the member itself (24-29)
    const uint32_t head = get_arg(args::wmc_head);
    const uint32_t share_begin = head & 0x3ff;
    const uint32_t share_end = (head >> 10) & 0x3ff;
    const bool inj = share_begin < share_end;
#ifdef CONV2D_HAS_BIAS
    // 0. The group's bias injector issues the bias's read before anything else it sets up (step 3).
    const bool bias_inj = (head >> 21) & 1;
    if (bias_inj) {
        DataflowBuffer b(dfb::cb_bias);
        b.reserve_back(N_b);
        const auto acc_bias = TensorAccessor(tensor::bias);
        const uint32_t bs = b.get_stride_size();
#ifdef CONV2D_WMC_BIAS_ROWS
        // Of each tile, the ROWS the NEOs' preload uses (see the head comment): row 0 of the tile's first two faces,
        // as one read from the tile's start through row 0 of its second face, into the same bytes of the tile's ring
        // slot. The stateful one-packet read path: per DRAM bank the command buffer keeps the bank's node and the
        // length; a bank holds every `banks`-th page, `pitch` bytes apart.
        const uint32_t rows_b = (b.get_entry_size() >> 2) + (b.get_entry_size() >> 6);  // a face and a face row
        const uint32_t banks = acc_bias.contiguous_page_stride();
        const uint32_t pitch = acc_bias.get_aligned_page_size();
        const uint32_t at = b.get_write_ptr();
        const CoreLocalMem<uint8_t> l1(uintptr_t{0});  // a read lands at its absolute L1 address
        for (uint32_t k = 0; k < banks && k < N_b; ++k) {
            uint64_t src = acc_bias.get_noc_addr(col_start + k);
            noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                PrecomposedUnicastEndpoint{}, rows_b, {.noc_addr = src}, user_txn);
            for (uint32_t j = k; j < N_b; j += banks, src += pitch) {
                noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    PrecomposedUnicastEndpoint{}, l1, rows_b, {.noc_addr = src}, {.offset_bytes = at + j * bs});
            }
        }
#else
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_bias, b, b.get_entry_size(), {.page_id = col_start + j}, {.offset_bytes = j * bs}, user_txn);
        }
#endif
    }
#endif
    // 1. Reserve the whole ring: every member's ring is fresh, so the slice sits at the same addresses on each.
    DataflowBuffer weight(dfb::cb_weight);
    weight.reserve_back(t_all);
    const uint32_t base = weight.get_write_ptr();
    const uint32_t stride = weight.get_stride_size();
    const uint32_t tile_bytes = weight.get_entry_size();
    uint32_t pushed = 0;          // slice tiles pushed here
    uint32_t dram = inj ? 0 : 2;  // 0: waits for its turn on DRAM, 1: its share is in flight, 2: landed (or no share)
#ifdef CONV2D_WMC_DCHAIN
    Semaphore<> dgo(sem::wmc_dgo);
    // The turn on DRAM goes on when this share's last read is issued, to the injector wmc_dram_readers ranks on
    // (wmc_dnext: NoC x << 16 | y, 0 if none; +1 on its wmc_dgo).
    auto hand_turn = [&]() __attribute__((always_inline)) {
        const uint32_t dn = get_arg(args::wmc_dnext);
        if (dn) {
            dgo.up(noc, dn >> 16, dn & 0xffff, 1);
        }
    };
#endif
    // 2. An injector whose turn on DRAM is the first issues its share's reads before anything else it sets up (slot e
    // is tile (k, n0 + j), e = k * N_b + j); the rest of the set-up runs while the share lands. The turn goes to the
    // injector wmc_dram_readers ranks on (wmc_dnext: NoC x << 16 | y, 0 if none; +1 on its wmc_dgo) when the last read
    // is issued.
    if ((head >> 20) & 1) {
        const auto acc_weight = TensorAccessor(tensor::weight);
#ifdef CONV2D_WSLOT
        // (the slice by groups: slot e's page by the slot order's stepping, as the PIPE wave)
        for (uint32_t e = share_begin; e < share_end;) {
            CONV2D_WSLOT_ROW(e, share_end) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_weight, weight, tile_bytes, {.page_id = page}, {.offset_bytes = e * stride}, user_txn);
                CONV2D_WSLOT_NEXT()
            }
        }
#else
        for (uint32_t e = share_begin; e < share_end; ++e) {
            const uint32_t k = e / N_b;
            noc.async_read<NocOptions::TXN_ID>(
                acc_weight,
                weight,
                tile_bytes,
                {.page_id = k * n_tiles + col_start + (e - k * N_b)},
                {.offset_bytes = e * stride},
                user_txn);
        }
#endif
        dram = 1;
#ifdef CONV2D_WMC_DCHAIN
        hand_turn();
#endif
    }
#ifdef CONV2D_HAS_BIAS
    // 3. The group's bias: its bias injector reads it from DRAM (step 0) and multicasts the tiles into the group's
    // rectangles with a flag behind them (step 5); every other member pushes its bias when the flag is up. Injector 0
    // sends its share once it has pushed its bias: two multicasts into one rectangle at once run far under one's rate,
    // and the compute preloads the bias before its first product.
    DataflowBuffer bias(dfb::cb_bias);
    if (!bias_inj) {
        bias.reserve_back(N_b);
    }
    Semaphore<> bias_landed(sem::wmc_bias);  // 1 once the group's bias has landed here (sent behind it)
    bool bias_pushed = false;
#endif
    // 4. No member tells injector 0 that its rings are reserved (see the head comment): a ring's slots are the same
    // L1 block on every member from the program's start, and the landing words are host-zeroed.
    const uint32_t rank = (head >> 22) & 0x1f;
    // The landing words: wmc_w<j> holds share j's END in slice tiles once share j has landed here (multicast behind
    // its data on the same path; host-zeroed). An injector's own word holds its END from the start: the source its
    // landing word is multicast from. The member pushes share `next` (its own once its reads have landed, any other
    // once its word is set), strictly in K order: a share's END is the next one's begin. One word a share: the host
    // declares CONV2D_WMC_HEAD_MAX_SHARES of them (kHeadMaxShares, conv2d_codegen_plan.hpp) and refuses a wave of more
    // shares (head_wave_args), so `rank` and `next` stay inside the array.
    static_assert(
        CONV2D_WMC_HEAD_MAX_SHARES == 9, "the head-first wave: a landing word below for each share the host allows");
    Semaphore<> words[CONV2D_WMC_HEAD_MAX_SHARES] = {
        Semaphore<>(sem::wmc_w0),
        Semaphore<>(sem::wmc_w1),
        Semaphore<>(sem::wmc_w2),
        Semaphore<>(sem::wmc_w3),
        Semaphore<>(sem::wmc_w4),
        Semaphore<>(sem::wmc_w5),
        Semaphore<>(sem::wmc_w6),
        Semaphore<>(sem::wmc_w7),
        Semaphore<>(sem::wmc_w8)};
    if (inj) {
        words[rank].set(share_end);
    }
    uint32_t next = 0;  // the share pushed next
    auto push_landed = [&]() __attribute__((always_inline)) {
        while (pushed < t_all) {
            uint32_t v;
            if (inj && next == rank) {
                if (dram != 2) {
                    break;
                }
                v = share_end;
            } else {
                v = words[next].value();
                if (v == 0) {
                    break;
                }
            }
            weight.push_back(v - pushed);
            pushed = v;
            ++next;
        }
    };
    // What only a sender needs (an injector, the bias injector): the group's one rectangle (a condition of the
    // head-first wave: Plan::head_wave).
    uint32_t sx = 0, sy = 0, ex = 0, ey = 0, dests = 0;
#ifdef CONV2D_HAS_BIAS
    if (inj || bias_inj) {
#else
    if (inj) {
#endif
        const uint32_t rc = get_arg(args::wmc_rc0);
        sx = rc & 0x3f, sy = (rc >> 6) & 0x3f, ex = (rc >> 12) & 0x3f, ey = (rc >> 18) & 0x3f;
        dests = (rc >> 24) & 0x3f;
    }
    // 5. The wave, as one loop of polls (the PIPE wave's): its turn on DRAM, its share's landing, the bias, its
    // pushes as the shares land here, and its send: injector 0 once the bias flag is up here, injector i >= 1 once
    // shares 0 .. i - 1 have landed here; its landing word behind it.
    bool sent = !inj;  // this injector's share and its landing word are issued
    // A chained injector looks every poll_every reads whether the bias or a share has landed here: often enough that
    // its cluster's first products are not held back, seldom enough that the polls do not slow its issue down.
    constexpr uint32_t poll_every = 8;
#ifdef CONV2D_HAS_BIAS
    // the group's bias, when its flag is up (the bias injector pushed its own when it landed)
    auto push_bias = [&]() __attribute__((always_inline)) {
        if (!bias_pushed && bias_landed.value() >= 1) {
            bias.push_back(N_b);
            bias_pushed = true;
        }
    };
    while (pushed < t_all || !sent || !bias_pushed) {
#else
    while (pushed < t_all || !sent) {
#endif
#ifdef CONV2D_WMC_DCHAIN
        if (dram == 0 && dgo.value() >= 1) {
            // A chained injector's issue: the bias and the shares before its own land here meanwhile, and its
            // cluster's first products run on them: it looks every poll_every reads.
            const auto acc_weight = TensorAccessor(tensor::weight);
#ifdef CONV2D_WSLOT
            for (uint32_t e = share_begin; e < share_end;) {
                CONV2D_WSLOT_ROW(e, share_end) {
                    if ((e - share_begin) % poll_every == poll_every - 1) {
#ifdef CONV2D_HAS_BIAS
                        push_bias();
#endif
                        push_landed();
                    }
                    noc.async_read<NocOptions::TXN_ID>(
                        acc_weight,
                        weight,
                        tile_bytes,
                        {.page_id = page},
                        {.offset_bytes = (e - pushed) * stride},
                        user_txn);
                    CONV2D_WSLOT_NEXT()
                }
            }
#else
            for (uint32_t e = share_begin; e < share_end; ++e) {
                const uint32_t k = e / N_b;
                if ((e - share_begin) % poll_every == poll_every - 1) {
#ifdef CONV2D_HAS_BIAS
                    push_bias();
#endif
                    push_landed();
                }
                noc.async_read<NocOptions::TXN_ID>(
                    acc_weight,
                    weight,
                    tile_bytes,
                    {.page_id = k * n_tiles + col_start + (e - k * N_b)},
                    {.offset_bytes = (e - pushed) * stride},
                    user_txn);
            }
#endif
            dram = 1;
            hand_turn();
        }
#endif
        // The reads of this hart's id: the bias (its injector's) and the share. With none in flight the bias has
        // landed, and so has a share whose reads are all issued.
        if ((dram == 1
#ifdef CONV2D_HAS_BIAS
             || (bias_inj && !bias_pushed)
#endif
                 ) &&
            noc.is_read_trid_flushed(user_txn.trid)) {
            if (dram == 1) {
                dram = 2;
            }
#ifdef CONV2D_HAS_BIAS
            if (bias_inj && !bias_pushed) {
                const uint32_t base_bias = bias.get_write_ptr();
                const uint32_t bias_stride = bias.get_stride_size();
                bias.push_back(N_b);
                bias_pushed = true;
                // into every rectangle of the group with the flag behind it (linked: the same path); the flag is this
                // member's own word, sent to the same word of the others
                bias_landed.set(1);
                if (dests) {
                    noc.async_write_multicast(
                        UnicastEndpoint{},
                        MulticastEndpoint{},
                        N_b * bias_stride,
                        dests,
                        {.addr = base_bias},
                        {sx, sy, ex, ey, base_bias},
                        true);
                    bias_landed.set_multicast(noc, sx, sy, ex, ey, dests);
                }
            }
#endif
        }
#ifdef CONV2D_HAS_BIAS
        push_bias();
#endif
        push_landed();
#ifdef CONV2D_HAS_BIAS
        if (!sent && dram == 2 && (rank != 0 || bias_pushed)) {
#else
        if (!sent && dram == 2) {
#endif
            if (next >= rank) {
                if (dests) {
                    const uint32_t slot = base + share_begin * stride;
                    noc.async_write_multicast(
                        UnicastEndpoint{},
                        MulticastEndpoint{},
                        (share_end - share_begin) * stride,
                        dests,
                        {.addr = slot},
                        {sx, sy, ex, ey, slot},
                        true);  // linked: its landing word follows it
                    words[rank].set_multicast(noc, sx, sy, ex, ey, dests);
                }
                sent = true;
            }
        }
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
#elif defined(CONV2D_WMC) && defined(CONV2D_WMC_PIPE)
    // ---- The PIPE wave: see the head comment. ----
    constexpr NocOptVals user_txn = {.trid = 0};
    // Untagged transfers (the multicasts, the semaphore increments) take the sticky tag: make it the user id.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
    const auto acc_weight = TensorAccessor(tensor::weight);
    constexpr uint32_t k_lo = get_arg(args::kw_lo_tiles);
    constexpr uint32_t t_lo = k_lo * N_b;                         // tiles of cb_weight
    constexpr uint32_t t_all = k_tiles * N_b;                     // tiles of the slice (cb_weight then cb_weight_hi)
    const uint32_t share_begin = get_arg(args::wmc_share_begin);  // this member's tiles [begin, end) of the slice
    const uint32_t share_end = get_arg(args::wmc_share_end);
    const bool inj = share_begin < share_end;
    const uint32_t g = get_arg(args::wmc_num_inj);
    const uint32_t rank = inj ? get_arg(args::wmc_rank) : g;  // g: not an injector
    // 1. Reserve the whole rings: every member's ring is fresh, so the slice sits at the same addresses on each.
    DataflowBuffer weight(dfb::cb_weight);
    weight.reserve_back(t_lo);
    const uint32_t base_lo = weight.get_write_ptr();
    const uint32_t stride = weight.get_stride_size();
    const uint32_t tile_bytes = weight.get_entry_size();
#ifdef CONV2D_SPLIT_W
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    weight_hi.reserve_back(t_all - t_lo);
    const uint32_t base_hi = weight_hi.get_write_ptr();
#endif
    uint32_t dram = inj ? 0 : 2;  // 0: waits for its turn on DRAM, 1: its share is in flight, 2: landed (or no share)
    Semaphore<> landed(sem::wmc_landed);  // the number of shares landed here (relayed behind each share)
    uint32_t pushed_lo = 0;
#ifdef CONV2D_SPLIT_W
    uint32_t pushed_hi = 0;
#endif
    auto push_to = [&](uint32_t end) __attribute__((always_inline)) {  // the rings up to slice tile `end`
        const uint32_t lo = end < t_lo ? end : t_lo;
        if (lo > pushed_lo) {
            weight.push_back(lo - pushed_lo);
            pushed_lo = lo;
        }
#ifdef CONV2D_SPLIT_W
        const uint32_t hi = end > t_lo ? end - t_lo : 0;
        if (hi > pushed_hi) {
            weight_hi.push_back(hi - pushed_hi);
            pushed_hi = hi;
        }
#endif
    };
    uint32_t q_p = 0;  // shares pushed here
    // The next share in K order, if it has landed here (its own: once it is read from DRAM).
    auto push_landed = [&]() __attribute__((always_inline)) {
        if (q_p < g && (q_p == rank ? dram == 2 : landed.value() >= q_p + 1)) {
            push_to((q_p + 1) * t_all / g);  // the host's split: share q = [q * T / g, (q + 1) * T / g)
            ++q_p;
        }
    };
    // 2. This member's share from DRAM into its own slots (entry e of a ring is tile (k, n0 + j), e = k * N_b + j;
    // offsets from the ring's write pointer, which each push moves on), before anything else this kernel sets up: the
    // rest of the set-up then runs while the share lands. The issue of a whole share takes this hart a while; with
    // `poll` it looks every push_every reads whether a share has landed here meanwhile and pushes it (this cluster's
    // unit 0 runs on the shares before its own; a poll slows the hart's issue down, so not at every read). The
    // injectors read wmc_dram_readers at a time in rank order: the turn goes to the injector that many ranks on
    // (wmc_dnext: NoC x << 16 | y, 0 if none; +1 on its wmc_dgo) when this share's last read is issued (its stream is
    // then over but for the reads in flight, and the next one's first reads queue behind them).
#ifdef CONV2D_WMC_DCHAIN
    Semaphore<> dgo(sem::wmc_dgo);
#endif
    auto read_share = [&](const bool poll) __attribute__((always_inline)) {
        constexpr uint32_t push_every = 16;
#ifdef CONV2D_WSLOT
        for (uint32_t e = share_begin; e < share_end;) {
            CONV2D_WSLOT_ROW(e, share_end) {
                if (poll && (e - share_begin) % push_every == push_every - 1) {
                    push_landed();
                }
                noc.async_read<NocOptions::TXN_ID>(
                    acc_weight,
                    weight,
                    tile_bytes,
                    {.page_id = page},
                    {.offset_bytes = (e - pushed_lo) * stride},
                    user_txn);
                CONV2D_WSLOT_NEXT()
            }
        }
#else
#ifdef CONV2D_WMC_BANK_READS
        const bool by_bank = !poll;
        if (by_bank) {
            // (nothing pushed yet: the rings' slots are at their first addresses)
            read_slots(
                acc_weight,
                share_begin,
                share_end,
                tile_bytes,
                col_start / N_b + rank,
                [&](uint32_t e) __attribute__((always_inline)) {
#ifdef CONV2D_WMC_SUB
                    return slice_page(e);
#else
                    const uint32_t k = e / N_b;
                    return k * n_tiles + col_start + (e - k * N_b);
#endif
                },
                [&](uint32_t e) __attribute__((always_inline)) {
#ifdef CONV2D_SPLIT_W
                    if (e >= t_lo) {
                        return base_hi + (e - t_lo) * stride;
                    }
#endif
                    return base_lo + e * stride;
                });
        }
#else
        constexpr bool by_bank = false;
#endif
        for (uint32_t e = by_bank ? share_end : share_begin; e < share_end; ++e) {
#ifdef CONV2D_WMC_SUB
            const uint32_t page = slice_page(e);
#else
            const uint32_t k = e / N_b;
            const uint32_t page = k * n_tiles + col_start + (e - k * N_b);
#endif
            if (poll && (e - share_begin) % push_every == push_every - 1) {
                push_landed();
            }
#ifdef CONV2D_SPLIT_W
            if (e >= t_lo) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_weight,
                    weight_hi,
                    tile_bytes,
                    {.page_id = page},
                    {.offset_bytes = (e - t_lo - pushed_hi) * stride},
                    user_txn);
                continue;
            }
#endif
            noc.async_read<NocOptions::TXN_ID>(
                acc_weight,
                weight,
                tile_bytes,
                {.page_id = page},
                {.offset_bytes = (e - pushed_lo) * stride},
                user_txn);
        }
#endif
        dram = 1;
#ifdef CONV2D_WMC_DCHAIN
        const uint32_t dn = get_arg(args::wmc_dnext);
        if (dn) {
            dgo.up(noc, dn >> 16, dn & 0xffff, 1);
        }
#endif
    };
#ifdef CONV2D_WMC_DCHAIN
    if (inj && rank < get_arg(args::wmc_dram_readers)) {
#else
    if (inj) {
#endif
        read_share(false);  // nothing has landed here yet
    }
#ifdef CONV2D_HAS_BIAS
    // 3. The bias: issued now, pushed when it has landed (step 5); nothing waits for it here.
    DataflowBuffer bias(dfb::cb_bias);
    bias.reserve_back(N_b);
    const uint32_t bias_stride = bias.get_stride_size();
    bool bias_pushed = false;
#ifdef CONV2D_WMC_BIAS
    // The group's bias by its bias injector (Plan::wmc_bias_inject): wmc_bias_inj = 1 reads it from DRAM and multicasts
    // it into the group's rectangles with a flag behind it; 0 pushes when the flag is up. A member outside the
    // rectangles (the pull) reads its own.
    const uint32_t base_bias = bias.get_write_ptr();
    Semaphore<> bias_landed(sem::wmc_bias);  // 1 once the group's bias has landed here (relayed behind it)
    const bool bias_inj = get_arg(args::wmc_bias_inj) == 1;
#ifdef CONV2D_WMC_SELF
    const bool bias_own = bias_inj || get_arg(args::wmc_self);
#else
    const bool bias_own = bias_inj;
#endif
#else
    constexpr bool bias_own = true;  // every member reads its own bias
#endif
    if (bias_own) {
        const auto acc_bias = TensorAccessor(tensor::bias);
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_bias,
                bias,
                bias.get_entry_size(),
                {.page_id = col_start + j},
                {.offset_bytes = j * bias_stride},
                user_txn);
        }
    }
#endif
    // A member outside the wave's rectangles (Plan::wmc_self_tail) pulls the slice from the nearest wave
    // member (wmc_src) share by share: c increments of its wmc_landed (one from each injector after its share has
    // landed in every rectangle) mean shares 0..c-1 have landed there. One read, one barrier and one push a share.
#ifdef CONV2D_WMC_SELF
    if (get_arg(args::wmc_self)) {
        const uint32_t src = get_arg(args::wmc_src);  // NoC x << 16 | y
#ifdef CONV2D_HAS_BIAS
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        bias.push_back(N_b);
#endif
        for (uint32_t q = 0; q < g; ++q) {
            const uint32_t q_begin = q * t_all / g;
            const uint32_t q_end = (q + 1) * t_all / g;
            landed.wait_min(q + 1);
            const uint32_t lo_end = q_end < t_lo ? q_end : t_lo;
            if (q_begin < lo_end) {  // offsets from the ring's write pointer, which each push moves on
                noc.async_read<NocOptions::TXN_ID>(
                    UnicastEndpoint{},
                    weight,
                    (lo_end - q_begin) * stride,
                    {.noc_x = src >> 16, .noc_y = src & 0xffff, .addr = base_lo + q_begin * stride},
                    {.offset_bytes = (q_begin - pushed_lo) * stride},
                    user_txn);
            }
#ifdef CONV2D_SPLIT_W
            const uint32_t hi_begin = q_begin > t_lo ? q_begin : t_lo;
            if (hi_begin < q_end) {
                noc.async_read<NocOptions::TXN_ID>(
                    UnicastEndpoint{},
                    weight_hi,
                    (q_end - hi_begin) * stride,
                    {.noc_x = src >> 16, .noc_y = src & 0xffff, .addr = base_hi + (hi_begin - t_lo) * stride},
                    {.offset_bytes = (hi_begin - t_lo - pushed_hi) * stride},
                    user_txn);
            }
#endif
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if (lo_end > pushed_lo) {
                weight.push_back(lo_end - pushed_lo);
                pushed_lo = lo_end;
            }
#ifdef CONV2D_SPLIT_W
            const uint32_t hi = q_end > t_lo ? q_end - t_lo : 0;
            if (hi > pushed_hi) {
                weight_hi.push_back(hi - pushed_hi);
                pushed_hi = hi;
            }
#endif
        }
        noc_async_read_set_trid(0, noc.get_noc_id());
        noc_async_write_set_trid(0, noc.get_noc_id());
        return;
    }
#endif
    // 4. Tell injector 0 this member's slots may be written (only it waits; every later send follows it through the
    // hand-overs).
    Semaphore<> ready(sem::wmc_ready);  // +1 from every other member once its rings are reserved
    if (rank != 0) {
        const uint32_t first = get_arg(args::wmc_first);  // injector 0: NoC x << 16 | y
        ready.up(noc, first >> 16, first & 0xffff, 1);
    }
    const uint32_t others = get_arg(args::wmc_others);  // the other members of the group
    const uint32_t num_rects = get_arg(args::wmc_num_rects);
    const uint32_t next = get_arg(args::wmc_next);
    // The group's rectangles, only as many as it has: every runtime argument read costs the hart time, and what an
    // injector runs before its share is sent delays the wave.
    uint32_t rect[3][5] = {};
    for (uint32_t r = 0; r < num_rects; ++r) {
        const uint32_t at[5] = {
            r == 0   ? get_arg(args::wmc_r0_sx)
            : r == 1 ? get_arg(args::wmc_r1_sx)
                     : get_arg(args::wmc_r2_sx),
            r == 0   ? get_arg(args::wmc_r0_sy)
            : r == 1 ? get_arg(args::wmc_r1_sy)
                     : get_arg(args::wmc_r2_sy),
            r == 0   ? get_arg(args::wmc_r0_ex)
            : r == 1 ? get_arg(args::wmc_r1_ex)
                     : get_arg(args::wmc_r2_ex),
            r == 0   ? get_arg(args::wmc_r0_ey)
            : r == 1 ? get_arg(args::wmc_r1_ey)
                     : get_arg(args::wmc_r2_ey),
            r == 0   ? get_arg(args::wmc_r0_dests)
            : r == 1 ? get_arg(args::wmc_r1_dests)
                     : get_arg(args::wmc_r2_dests)};
        for (uint32_t i = 0; i < 5; ++i) {
            rect[r][i] = at[i];
        }
    }
    Semaphore<> tok[3] = {Semaphore<>(sem::wmc_tok0), Semaphore<>(sem::wmc_tok1), Semaphore<>(sem::wmc_tok2)};
    Semaphore<> val(sem::wmc_val);
    // The share into the same slots of rectangle r of the group (one multicast, linked to the landing value relayed
    // behind it).
    auto send_to = [&](uint32_t r) __attribute__((always_inline)) {
        UnicastEndpoint src_ep;
        MulticastEndpoint dst_ep;
        auto one = [&](uint32_t slot, uint32_t bytes) __attribute__((always_inline)) {
            noc.async_write_multicast(
                src_ep,
                dst_ep,
                bytes,
                rect[r][4],
                {.addr = slot},
                {rect[r][0], rect[r][1], rect[r][2], rect[r][3], slot},
                true);  // linked: the landing value relayed behind it follows on the same path
        };
        const uint32_t lo_end = share_end < t_lo ? share_end : t_lo;
        if (share_begin < lo_end) {
            one(base_lo + share_begin * stride, (lo_end - share_begin) * stride);
        }
#ifdef CONV2D_SPLIT_W
        const uint32_t hi_begin = share_begin > t_lo ? share_begin : t_lo;
        if (hi_begin < share_end) {
            one(base_hi + (hi_begin - t_lo) * stride, (share_end - hi_begin) * stride);
        }
#endif
    };
    // 5. The wave, as one loop of polls: nothing this hart does waits behind something else it does.
    //   - its turn on DRAM (wmc_dgo), its share's issue and its landing;
    //   - its bias: pushed when its own read has landed, or when the group's has (wmc_bias);
    //   - its sends: rectangle r once injector rank - 1 is done there (wmc_tok<r>; injector 0 once every member has
    //     reserved its rings), one rectangle at a time, the landing value rank + 1 relayed behind the share; r is
    //     handed on when the share has landed there (its acknowledgements), so the values a member sees are monotone;
    //   - its pushes, share by share in K order as they land here (its own once it is read): the compute starts unit
    //     0's product on the first shares (CONV2D_WMC_PROGRESSIVE).
    uint32_t r_s = inj ? 0 : num_rects;  // rectangles this injector is done with
    bool busy = false;                   // its multicast into r_s is in flight
    bool may_send = rank != 0;           // injector 0: every member is ready
    if (inj) {
        val.set(rank + 1);  // "the shares up to this one have landed here"
    }
#ifdef CONV2D_HAS_BIAS
    while (q_p < g || r_s < num_rects || !bias_pushed) {
#else
    while (q_p < g || r_s < num_rects) {
#endif
#ifdef CONV2D_WMC_DCHAIN
        if (dram == 0 && dgo.value() >= 1) {
            read_share(true);
        }
#endif
        // The reads of this hart's id: the bias (if it reads one) and the share. With none in flight the bias has
        // landed, and so has a share whose reads are all issued.
        if ((dram == 1
#ifdef CONV2D_HAS_BIAS
             || (bias_own && !bias_pushed)
#endif
                 ) &&
            noc.is_read_trid_flushed(user_txn.trid)) {
            if (dram == 1) {
                dram = 2;
            }
#ifdef CONV2D_HAS_BIAS
            if (bias_own && !bias_pushed) {
                bias.push_back(N_b);
                bias_pushed = true;
#ifdef CONV2D_WMC_BIAS
                if (bias_inj) {
                    // into every rectangle of the group with the flag behind it (linked: the same path); the write
                    // barrier lets the flag leave wmc_val before a share's landing value is set there
                    val.set(1);
                    for (uint32_t r = 0; r < num_rects; ++r) {
                        if (rect[r][4]) {
                            noc.async_write_multicast(
                                UnicastEndpoint{},
                                MulticastEndpoint{},
                                N_b * bias_stride,
                                rect[r][4],
                                {.addr = base_bias},
                                {rect[r][0], rect[r][1], rect[r][2], rect[r][3], base_bias},
                                true);
                            val.relay_multicast(
                                noc, bias_landed, rect[r][0], rect[r][1], rect[r][2], rect[r][3], rect[r][4]);
                        }
                    }
                    noc.async_write_barrier();
                    if (inj) {
                        val.set(rank + 1);
                    }
                }
#endif
            }
#endif
        }
#if defined(CONV2D_HAS_BIAS) && defined(CONV2D_WMC_BIAS)
        if (!bias_own && !bias_pushed && bias_landed.value() >= 1) {
            bias.push_back(N_b);
            bias_pushed = true;
        }
        if (r_s < num_rects && dram == 2 && (!bias_inj || bias_pushed)) {
#else
        if (r_s < num_rects && dram == 2) {
#endif
            if (busy && ncrisc_noc_nonposted_writes_flushed(noc.get_noc_id())) {
                busy = false;
                if (rank != g - 1) {
                    tok[r_s].up(noc, next >> 16, next & 0xffff, 1);
                }
                ++r_s;
            }
            if (!busy && r_s < num_rects) {
                if (!may_send) {
                    may_send = ready.value() >= others;
                }
                if (may_send && (rank == 0 || tok[r_s].value() >= 1)) {
                    if (rect[r_s][4]) {
                        send_to(r_s);
                        val.relay_multicast(
                            noc, landed, rect[r_s][0], rect[r_s][1], rect[r_s][2], rect[r_s][3], rect[r_s][4]);
                        busy = true;
                    } else {
                        if (rank != g - 1) {
                            tok[r_s].up(noc, next >> 16, next & 0xffff, 1);
                        }
                        ++r_s;
                    }
                }
            }
#ifdef CONV2D_WMC_SELF
            if (r_s == num_rects) {
                // the share has landed in every rectangle: count it at the members that pull the slice (at most two a
                // group: a single-member first and last row)
                for (uint32_t t = 0; t < get_arg(args::wmc_nself); ++t) {
                    const uint32_t xy = t == 0 ? get_arg(args::wmc_self0) : get_arg(args::wmc_self1);
                    landed.up(noc, xy >> 16, xy & 0xffff, 1);
                }
            }
#endif
        }
        push_landed();
    }
    noc.async_atomic_barrier();
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
#elif defined(CONV2D_WMC)
    constexpr NocOptVals user_txn = {.trid = 0};
    // Untagged transfers (the multicasts, the semaphore increments) take the sticky tag: make it the user id.
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
    const auto acc_weight = TensorAccessor(tensor::weight);
    constexpr uint32_t k_lo = get_arg(args::kw_lo_tiles);
    constexpr uint32_t t_lo = k_lo * N_b;                         // tiles of cb_weight
    constexpr uint32_t t_all = k_tiles * N_b;                     // tiles of the slice (cb_weight then cb_weight_hi)
    const uint32_t share_begin = get_arg(args::wmc_share_begin);  // this member's tiles [begin, end) of the slice
    const uint32_t share_end = get_arg(args::wmc_share_end);
    const uint32_t others = get_arg(args::wmc_others);  // the other members of the group
    const uint32_t num_rects = get_arg(args::wmc_num_rects);
    // The group's rectangles, only as many as it has: every runtime argument read costs the hart time, and what an
    // injector runs before its share is sent delays the wave.
    uint32_t rect[3][5] = {};
    for (uint32_t r = 0; r < num_rects; ++r) {
        const uint32_t at[5] = {
            r == 0   ? get_arg(args::wmc_r0_sx)
            : r == 1 ? get_arg(args::wmc_r1_sx)
                     : get_arg(args::wmc_r2_sx),
            r == 0   ? get_arg(args::wmc_r0_sy)
            : r == 1 ? get_arg(args::wmc_r1_sy)
                     : get_arg(args::wmc_r2_sy),
            r == 0   ? get_arg(args::wmc_r0_ex)
            : r == 1 ? get_arg(args::wmc_r1_ex)
                     : get_arg(args::wmc_r2_ex),
            r == 0   ? get_arg(args::wmc_r0_ey)
            : r == 1 ? get_arg(args::wmc_r1_ey)
                     : get_arg(args::wmc_r2_ey),
            r == 0   ? get_arg(args::wmc_r0_dests)
            : r == 1 ? get_arg(args::wmc_r1_dests)
                     : get_arg(args::wmc_r2_dests)};
        for (uint32_t i = 0; i < 5; ++i) {
            rect[r][i] = at[i];
        }
    }
    Semaphore<> ready(sem::wmc_ready);    // +1 from every other member once its rings are reserved
    Semaphore<> landed(sem::wmc_landed);  // the number of shares landed here (relayed behind each share)
#ifdef CONV2D_HAS_BIAS
#ifdef CONV2D_WMC_BIAS
    // The group's bias by its bias injector (Plan::wmc_bias_inject): this member's slots are reserved now, and filled
    // by the injector's multicast (wmc_bias_inj = 0: it waits for the flag) or by its own read (1: the injector).
    DataflowBuffer bias(dfb::cb_bias);
    bias.reserve_back(N_b);
    const uint32_t base_bias = bias.get_write_ptr();
    const uint32_t bias_stride = bias.get_stride_size();
    Semaphore<> bias_landed(sem::wmc_bias);  // 1 once the group's bias has landed here (relayed behind it)
    bool bias_pushed = false;
    auto read_bias = [&]() __attribute__((always_inline)) {
        const auto acc_bias = TensorAccessor(tensor::bias);
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_bias,
                bias,
                bias.get_entry_size(),
                {.page_id = col_start + j},
                {.offset_bytes = j * bias_stride},
                user_txn);
        }
    };
#else
    // Every member reads its own bias, first of all (a group whose own reads are few tiles on the part's DRAM, or a
    // plan bound by the part's DRAM: Plan::wmc_bias_inject says no).
    {
        DataflowBuffer bias(dfb::cb_bias);
        const auto acc_bias = TensorAccessor(tensor::bias);
        const uint32_t stride = bias.get_stride_size();
        bias.reserve_back(N_b);
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_bias,
                bias,
                bias.get_entry_size(),
                {.page_id = col_start + j},
                {.offset_bytes = j * stride},
                user_txn);
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        bias.push_back(N_b);
    }
#endif
#endif
    // 1. Reserve the whole rings: every member's ring is fresh, so the slice sits at the same addresses on each.
    DataflowBuffer weight(dfb::cb_weight);
    weight.reserve_back(t_lo);
    const uint32_t base_lo = weight.get_write_ptr();
    const uint32_t stride = weight.get_stride_size();
    const uint32_t tile_bytes = weight.get_entry_size();
#ifdef CONV2D_SPLIT_W
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    weight_hi.reserve_back(t_all - t_lo);
    const uint32_t base_hi = weight_hi.get_write_ptr();
#endif
    // A member outside the wave's rectangles (Plan::wmc_self_tail) pulls the slice from the nearest wave
    // member (wmc_src) share by share: c increments of its wmc_landed (one from each injector after its multicast's
    // write barrier) mean shares 0..c-1 have landed in the rectangles, since injector q sends only after q - 1 has
    // handed the rectangles on. One read, one barrier and one push a share: the compute's progressive unit 0 sees the
    // same share boundaries.
#ifdef CONV2D_WMC_SELF
    if (get_arg(args::wmc_self)) {
        const uint32_t g = get_arg(args::wmc_num_inj);
        const uint32_t src = get_arg(args::wmc_src);  // NoC x << 16 | y
#if defined(CONV2D_HAS_BIAS) && defined(CONV2D_WMC_BIAS)
        read_bias();  // outside the wave's rectangles: its bias from DRAM itself
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        bias.push_back(N_b);
#endif
        uint32_t pushed_lo = 0;
#ifdef CONV2D_SPLIT_W
        uint32_t pushed_hi = 0;
#endif
        for (uint32_t q = 0; q < g; ++q) {
            const uint32_t q_begin = q * t_all / g;
            const uint32_t q_end = (q + 1) * t_all / g;
            landed.wait_min(q + 1);
            const uint32_t lo_end = q_end < t_lo ? q_end : t_lo;
            if (q_begin < lo_end) {  // offsets from the ring's write pointer, which each push moves on
                noc.async_read<NocOptions::TXN_ID>(
                    UnicastEndpoint{},
                    weight,
                    (lo_end - q_begin) * stride,
                    {.noc_x = src >> 16, .noc_y = src & 0xffff, .addr = base_lo + q_begin * stride},
                    {.offset_bytes = (q_begin - pushed_lo) * stride},
                    user_txn);
            }
#ifdef CONV2D_SPLIT_W
            const uint32_t hi_begin = q_begin > t_lo ? q_begin : t_lo;
            if (hi_begin < q_end) {
                noc.async_read<NocOptions::TXN_ID>(
                    UnicastEndpoint{},
                    weight_hi,
                    (q_end - hi_begin) * stride,
                    {.noc_x = src >> 16, .noc_y = src & 0xffff, .addr = base_hi + (hi_begin - t_lo) * stride},
                    {.offset_bytes = (hi_begin - t_lo - pushed_hi) * stride},
                    user_txn);
            }
#endif
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            if (lo_end > pushed_lo) {
                weight.push_back(lo_end - pushed_lo);
                pushed_lo = lo_end;
            }
#ifdef CONV2D_SPLIT_W
            const uint32_t hi = q_end > t_lo ? q_end - t_lo : 0;
            if (hi > pushed_hi) {
                weight_hi.push_back(hi - pushed_hi);
                pushed_hi = hi;
            }
#endif
        }
        noc_async_read_set_trid(0, noc.get_noc_id());
        noc_async_write_set_trid(0, noc.get_noc_id());
        return;
    }
#endif
    // 2. Tell injector 0 this member's slots may be written (only it waits; every later send follows it through the
    // hand-overs).
    if (!(share_begin < share_end && get_arg(args::wmc_rank) == 0)) {
        const uint32_t first = get_arg(args::wmc_first);  // injector 0: NoC x << 16 | y
        ready.up(noc, first >> 16, first & 0xffff, 1);
    }
    // 3. This member's share from DRAM into its own slots (entry e of a ring is tile (k, n0 + j), e = k * N_b + j).
    // The injectors read kWmcDramReaders at a time in rank order: rank r >= L starts once rank r - L is done
    // (wmc_dgo, +1 from it), so the first shares are read at the part's DRAM rate shared by few.
#if defined(CONV2D_HAS_BIAS) && defined(CONV2D_WMC_BIAS)
    // wmc_bias_inj: 1, the group's bias injector: the bias from DRAM, then into every rectangle of the group with the
    // flag behind it (linked: the same path); the write barrier lets the flag leave wmc_val before a share's landing
    // value is set there (this member may inject a share too). 0, the flag (waited for below).
    if (get_arg(args::wmc_bias_inj) == 1) {
        read_bias();
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        bias.push_back(N_b);
        bias_pushed = true;
        Semaphore<> flag(sem::wmc_val);
        flag.set(1);
        for (uint32_t r = 0; r < num_rects; ++r) {
            if (rect[r][4]) {
                noc.async_write_multicast(
                    UnicastEndpoint{},
                    MulticastEndpoint{},
                    N_b * bias_stride,
                    rect[r][4],
                    {.addr = base_bias},
                    {rect[r][0], rect[r][1], rect[r][2], rect[r][3], base_bias},
                    true);
                flag.relay_multicast(noc, bias_landed, rect[r][0], rect[r][1], rect[r][2], rect[r][3], rect[r][4]);
            }
        }
        noc.async_write_barrier();
    }
#endif
#ifdef CONV2D_WMC_DCHAIN
    Semaphore<> dgo(sem::wmc_dgo);
    if (share_begin < share_end && get_arg(args::wmc_rank) >= get_arg(args::wmc_dram_readers)) {
#if defined(CONV2D_HAS_BIAS) && defined(CONV2D_WMC_BIAS)
        if (!bias_pushed) {  // a chained injector: its bias before it waits for its turn on DRAM
            bias_landed.wait_min(1);
            bias.push_back(N_b);
            bias_pushed = true;
        }
#endif
        dgo.wait_min(1);
    }
#endif
#ifdef CONV2D_WSLOT
    for (uint32_t e = share_begin; e < share_end;) {
        CONV2D_WSLOT_ROW(e, share_end) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_weight, weight, tile_bytes, {.page_id = page}, {.offset_bytes = e * stride}, user_txn);
            CONV2D_WSLOT_NEXT()
        }
    }
#else
    for (uint32_t e = share_begin; e < share_end; ++e) {
#ifdef CONV2D_WMC_SUB
        const uint32_t page = slice_page(e);
#else
        const uint32_t k = e / N_b;
        const uint32_t page = k * n_tiles + col_start + (e - k * N_b);
#endif
#ifdef CONV2D_SPLIT_W
        if (e >= t_lo) {
            noc.async_read<NocOptions::TXN_ID>(
                acc_weight, weight_hi, tile_bytes, {.page_id = page}, {.offset_bytes = (e - t_lo) * stride}, user_txn);
            continue;
        }
#endif
        noc.async_read<NocOptions::TXN_ID>(
            acc_weight, weight, tile_bytes, {.page_id = page}, {.offset_bytes = e * stride}, user_txn);
    }
#endif
#if defined(CONV2D_HAS_BIAS) && defined(CONV2D_WMC_BIAS)
    if (!bias_pushed) {  // the bias lands while this member's share (if it has one) is in flight
        bias_landed.wait_min(1);
        bias.push_back(N_b);
    }
#endif
    noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
#ifdef CONV2D_WMC_DCHAIN
    if (get_arg(args::wmc_dnext)) {  // the injector L ranks on: NoC x << 16 | y, 0 if none
        const uint32_t dn = get_arg(args::wmc_dnext);
        dgo.up(noc, dn >> 16, dn & 0xffff, 1);
    }
#endif
    // 4. The share into the same slots of rectangle r of the group (one multicast, linked to the landing value
    // relayed behind it).
    auto send_to = [&](uint32_t r) __attribute__((always_inline)) {
        if (rect[r][4] == 0) {
            return;
        }
        UnicastEndpoint src_ep;
        MulticastEndpoint dst_ep;
        auto one = [&](uint32_t slot, uint32_t bytes) __attribute__((always_inline)) {
            noc.async_write_multicast(
                src_ep,
                dst_ep,
                bytes,
                rect[r][4],
                {.addr = slot},
                {rect[r][0], rect[r][1], rect[r][2], rect[r][3], slot},
                true);  // linked: the landing value relayed behind it follows on the same path
        };
        const uint32_t lo_end = share_end < t_lo ? share_end : t_lo;
        if (share_begin < lo_end) {
            one(base_lo + share_begin * stride, (lo_end - share_begin) * stride);
        }
#ifdef CONV2D_SPLIT_W
        const uint32_t hi_begin = share_begin > t_lo ? share_begin : t_lo;
        if (hi_begin < share_end) {
            one(base_hi + (hi_begin - t_lo) * stride, (share_end - hi_begin) * stride);
        }
#endif
    };
    // 5. The wave: the shares go down the injectors in rank order (= K order); injector i feeds the rectangles one
    // after another (rectangle r waits for injector i - 1 to be done there: wmc_tok<r>), so the R rectangles are fed by
    // R consecutive injectors at once and every member receives the shares in K order. A share landed in rectangle r
    // (write barrier) is counted at r's members before r is handed on, so a member's count says how many of the
    // shares before its next expected one have landed, and this hart pushes the ring share by share: the compute
    // starts unit 0's product on the first shares (CONV2D_WMC_PROGRESSIVE).
    {
        const uint32_t g = get_arg(args::wmc_num_inj);
        const bool inj = share_begin < share_end;
        const uint32_t rank = inj ? get_arg(args::wmc_rank) : g;
        const uint32_t next = get_arg(args::wmc_next);
        Semaphore<> tok[3] = {Semaphore<>(sem::wmc_tok0), Semaphore<>(sem::wmc_tok1), Semaphore<>(sem::wmc_tok2)};
        Semaphore<> val(sem::wmc_val);
        uint32_t pushed_lo = 0;
#ifdef CONV2D_SPLIT_W
        uint32_t pushed_hi = 0;
#endif
        auto push_to = [&](uint32_t end) __attribute__((always_inline)) {  // the rings up to slice tile `end`
            const uint32_t lo = end < t_lo ? end : t_lo;
            if (lo > pushed_lo) {
                weight.push_back(lo - pushed_lo);
                pushed_lo = lo;
            }
#ifdef CONV2D_SPLIT_W
            const uint32_t hi = end > t_lo ? end - t_lo : 0;
            if (hi > pushed_hi) {
                weight_hi.push_back(hi - pushed_hi);
                pushed_hi = hi;
            }
#endif
        };
        for (uint32_t q = 0; q < g; ++q) {
            const uint32_t q_end = (q + 1) * t_all / g;  // the host's split: share q = [q * T / g, (q + 1) * T / g)
            if (q == rank) {
                if (rank == 0) {
                    ready.wait_min(others);  // every member has reserved its rings
                }
                // wmc_val holds q + 1, relayed into the rectangle's wmc_landed behind the share on the same path (the
                // data is linked to it): "the shares up to q have landed here". One write barrier before the hand-over
                // keeps the values monotone at every receiver.
                val.set(q + 1);
                for (uint32_t r = 0; r < num_rects; ++r) {
                    if (rank != 0) {
                        tok[r].wait_min(1);
                    }
                    if (rect[r][4]) {
                        send_to(r);
                        val.relay_multicast(noc, landed, rect[r][0], rect[r][1], rect[r][2], rect[r][3], rect[r][4]);
                        noc.async_write_barrier();
                    }
                    if (rank != g - 1) {
                        tok[r].up(noc, next >> 16, next & 0xffff, 1);
                    }
                }
#ifdef CONV2D_WMC_SELF
                // the share has landed in every rectangle (the write barriers above): count it at the members that
                // pull the slice (at most two a group: a single-member first and last row)
                for (uint32_t t = 0; t < get_arg(args::wmc_nself); ++t) {
                    const uint32_t xy = t == 0 ? get_arg(args::wmc_self0) : get_arg(args::wmc_self1);
                    landed.up(noc, xy >> 16, xy & 0xffff, 1);
                }
#endif
            } else {
                landed.wait_min(q + 1);
            }
            push_to(q_end);
        }
    }
    noc.async_atomic_barrier();
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
#else
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
    const auto acc_bias = TensorAccessor(tensor::bias);
    // [1, 1, 1, C_out] in tiles: one tile-row, page j holds channels 32j..32j+31 in its row 0.
    for (uint32_t j = 0; j < N_b; ++j) {
        noc.async_read<NocOptions::TXN_ID>(acc_bias, bias, {.page_id = col_start + j}, {});
    }
#endif
    // The slice's first k_lo K tiles fill cb_weight; with the K split (CONV2D_SPLIT_W, k_ring_split_tiles) the rest
    // fill cb_weight_hi, k-major in the same way.
    constexpr uint32_t k_lo = get_arg(args::kw_lo_tiles);
    DataflowBuffer weight(dfb::cb_weight);
    const auto acc_weight = TensorAccessor(tensor::weight);
    for (uint32_t k = 0; k < k_lo; ++k) {
        const uint32_t row_page = k * n_tiles + col_start;
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(acc_weight, weight, {.page_id = row_page + j}, {});
        }
    }
#ifdef CONV2D_SPLIT_W
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    for (uint32_t k = k_lo; k < k_tiles; ++k) {
        const uint32_t row_page = k * n_tiles + col_start;
        for (uint32_t j = 0; j < N_b; ++j) {
            noc.async_read<NocOptions::TXN_ID>(acc_weight, weight_hi, {.page_id = row_page + j}, {});
        }
    }
#else
    static_assert(k_lo == k_tiles, "one weight ring holds the whole slice");
#endif
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
#endif
}
