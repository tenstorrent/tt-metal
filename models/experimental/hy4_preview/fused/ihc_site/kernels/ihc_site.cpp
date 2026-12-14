// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused iHC site of Hy4-preview decode for 8 token rows on one chip (fused/ihc_site/op.py builds the programs,
// layout.py documents the pages). One source for the three RISC roles of each of the K site cores; core k owns the
// hidden columns [k C / K, (k + 1) C / K) of every stream.
//
// Stages (compile-time flags do_post / do_pre select them; both = post-mix of one sublayer + pre-mix of the next):
//   post     streams += post_j * F, in place, SFPU fp32; with do_pre the squares of the new streams are summed too
//   ss       (do_pre without do_post) sum of squares of the streams, SFPU fp32
//   project  streams @ fn^T, FPU HiFi4 with fp32 accumulation, one [16, 32] x [32, 16] matmul per pair of faces
//            (19-bit operands: 5e-4 relative); or with sfpu_proj in the SFPU, fp32 throughout, one streams page
//            against its four fn pages at a time
//   exchange every core sends its partial (projection, sum of squares; 512 B) to every core; each core sums the K
//            partials in core order, so all of them hold the same coefficients. With root_exchange (more than 16
//            cores) the partials go to the root core only, which multicasts the coefficient page it derives.
//   param    rsqrt, sigmoid parametrisation, every coefficient broadcast over its own cell of the coefficient page
//            (kept in DEST for the mix and packed to the state tensor for the post-mix that follows the sublayer)
//   mix      y = sum_j pre_j * stream j, SFPU fp32, packed to the rows tensor; y^2 summed
//   stat     every core sends its sum of y^2 (256 B) to the root core, which leaves 1 / RMS(y) per token row
//   norm     (norm_out, the layer program's form; needs root_exchange) the root core multicasts 1 / RMS(y) to the
//            site cores; every core leaves x = y * (1 / RMS(y) of the row) * gamma, fp32 in the SFPU and packed as
//            BF16, in its shard of the xn tensor, writes that shard into the staging buffer of the chip's sender
//            core and counts itself in a persistent word of the root core; the root core, once all K are in, makes
//            the sender's op ready (fused/layer_common: the broadcast of the layer input to every chip)
//
// Waits (who produces what each wait needs):
//   compute  tensor-backed input CBs: this core's reader pushes them unconditionally at start;
//            cb_xchg: this core's reader, after K increments of sem_part, one from every core's writer, each sent
//            once that core's compute packed its partial (which needs only that core's own inputs);
//            cb_xchg2 (root): the root's reader after K increments of sem_stat, one from every writer after its
//            core's mix (which needs only cb_xchg);
//            cb_part reserve (1 page): free at start, and freed again by this core's writer after the first send.
//   writer   cb_part twice: this core's compute, after project and after mix.
//   reader   the two semaphores above. No wait depends on a later stage of another core.
//   root_exchange: only the root's reader waits for sem_part, and only the root's compute for cb_xchg; the root's
//            reader then waits for cb_coef_out (the root's compute, after param) and multicasts it; every other
//            reader waits for one increment of sem_coef (that multicast) and presents cb_coef2 to its compute. The
//            multicast is the only one in the program and nothing else is on the NoC while it runs: every partial
//            has arrived, and no core sends its sum of y^2 before it holds the coefficients.
//   norm_out: every reader but the root's waits for a second increment of sem_coef (the root's multicast of the
//            statistic, which follows the root's compute packing it, which needs only sem_stat); compute then waits
//            for cb_stat_in (its reader, after that), cb_gamma (presented at once) and its own cb_y; the writer for
//            cb_xn (its compute); the root's writer for K counts in the gather word (one from every writer, its own
//            included), bounded: when the bound runs out it leaves a code in the status word and makes the op ready
//            all the same, so the program ends.

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// (HY4_IHC_UP_OS bit 2, below: the two data-movement kernels at -Os: they wait for words and issue NoC commands)
#if defined(HY4_IHC_UP_OS) && (HY4_IHC_UP_OS & 4)
#pragma GCC optimize("Os")
#endif
#include "api/dataflow/dataflow_api.h"
#else
// HY4_IHC_OPT_SIZE (op.py: the environment's HY4_IHC_OPT_SIZE; unset: the build as it is, -O3): the compute part built
// smaller. Its three threads are 24.9 KB at -O3 and make the site the LARGEST kernel group of P1, of the MLP program
// and of HEAD: with P2's 22.4 KB the three programs of a layer do not fit the default kernel-config ring (70.7 KB)
// and about one launch a layer is recorded with a stall (fused/model tests/test_launch_ring.py). 1: -Os, 2: -O2,
// 3: -Oz.
#if defined(HY4_IHC_OPT_SIZE) && HY4_IHC_OPT_SIZE == 1
#pragma GCC optimize("Os")
#elif defined(HY4_IHC_OPT_SIZE) && HY4_IHC_OPT_SIZE == 2
#pragma GCC optimize("O2")
#elif defined(HY4_IHC_OPT_SIZE) && HY4_IHC_OPT_SIZE == 3
#pragma GCC optimize("Oz")
#endif
// HY4_IHC_UP_OS (op.py IhcSite.split_os; a split site's and a tail's builds only): the UNPACK and PACK threads at -Os,
// the math thread (the SFPU sweeps: where a site's time goes) as it is. The two threads' text is LLK glue inlined
// at every call site; a program's entry in the launch ring is its largest kernel group, which the site is.
// The define's value: bit 0 the unpack thread, bit 1 the pack thread.
#if defined(HY4_IHC_UP_OS) && !defined(HY4_IHC_OPT_SIZE) && \
    ((defined(TRISC_UNPACK) && (HY4_IHC_UP_OS & 1)) || (defined(TRISC_PACK) && (HY4_IHC_UP_OS & 2)))
#pragma GCC optimize("Os")
#endif
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif
#ifdef TRISC_PACK
#include "llk_pack_common.h"
#endif
#include "ihc_sfpu.hpp"
#endif

namespace {
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_xmm = get_named_compile_time_arg_val("cb_xmm");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_f = get_named_compile_time_arg_val("cb_f");
constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
constexpr uint32_t cb_const = get_named_compile_time_arg_val("cb_const");
constexpr uint32_t cb_xchg = get_named_compile_time_arg_val("cb_xchg");
constexpr uint32_t cb_xchg2 = get_named_compile_time_arg_val("cb_xchg2");
constexpr uint32_t cb_xout = get_named_compile_time_arg_val("cb_xout");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("cb_y");
constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
constexpr uint32_t cb_coef_out = get_named_compile_time_arg_val("cb_coef_out");
constexpr uint32_t cb_stat = get_named_compile_time_arg_val("cb_stat");
constexpr uint32_t cb_dbg = get_named_compile_time_arg_val("cb_dbg");
constexpr uint32_t cb_coef2 = get_named_compile_time_arg_val("cb_coef2");
constexpr uint32_t cb_stat_in = get_named_compile_time_arg_val("cb_stat_in");
constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
// the layer program's form of the pre-mix: the norm on the site cores and the hand-over of its result to the chip's
// sender core (see "norm" above)
constexpr bool norm_out = get_named_compile_time_arg_val("norm_out") == 1;
constexpr uint32_t norm_wait_limit = get_named_compile_time_arg_val("norm_wait_limit");
constexpr uint32_t K = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t px = get_named_compile_time_arg_val("x_pages");  // streams pages of this core
constexpr uint32_t py = px / 4;                                     // rows pages of this core
constexpr bool do_post = get_named_compile_time_arg_val("do_post") == 1;
constexpr bool do_pre = get_named_compile_time_arg_val("do_pre") == 1;
constexpr bool probe = get_named_compile_time_arg_val("probe") == 1;
constexpr bool f_fp32 = get_named_compile_time_arg_val("f_fp32") == 1;
constexpr uint32_t sem_part = get_named_compile_time_arg_val("sem_part");
constexpr uint32_t sem_stat = get_named_compile_time_arg_val("sem_stat");
constexpr uint32_t sem_coef = get_named_compile_time_arg_val("sem_coef");
// partials to the root core only, coefficients back by one multicast (instead of every core to every core)
constexpr bool root_exchange = get_named_compile_time_arg_val("root_exchange") == 1;
// stop after a stage (latency breakdown only): 0 = run everything, 1 = after post / ss, 2 = after project,
// 3 = after param, 4 = after mix (no statistic)
constexpr uint32_t stop_after = get_named_compile_time_arg_val("stop_after");
// the 4 streams pages of a batch in one unpacker run (16 faces) instead of 4 (latency experiment)
constexpr bool block_unpack = get_named_compile_time_arg_val("block_unpack") == 1;
// fallback, chosen from the probe: unpack pages into DEST slots 0..3 only and move those that belong higher with
// the SFPU (the unpacker's reach beyond slot 3 of an fp32 DEST is what the probe checks)
constexpr bool low_unpack = get_named_compile_time_arg_val("low_unpack") == 1;
// fallback projection: the streams page and the fn^T page as [32, 32] tiles, one standard full-tile matmul per
// page (twice the multiplies; chosen by the tests if the [16, 32] x [32, 16] form is off on the device)
constexpr bool mm32 = get_named_compile_time_arg_val("mm32") == 1;
constexpr uint32_t mm_tiles = mm32 ? px : 2 * px;
// the projection in the SFPU instead of the FPU: cb_w then holds fp32 fn pages, four per streams page
// (layout.py fn_to_row_pages), and cb_xmm is not used
constexpr bool sfpu_proj = get_named_compile_time_arg_val("sfpu_proj") == 1;
constexpr uint32_t w_tiles = sfpu_proj ? 4 * px : mm_tiles;
// fn^T and the constants of the site come from DRAM tensors that hold every site (the reader fetches this core's
// pages of the site given by its runtime args) instead of from L1 tensors of one site
constexpr bool site_dram = get_named_compile_time_arg_val("site_dram") == 1;
// norm_out with the norm's weight in a third DRAM tensor of all sites (its rows pages, per site): the reader fetches
// this core's pages into cb_gamma, which is then a buffer of the program instead of an L1 tensor of one norm
constexpr bool gamma_dram = get_named_compile_time_arg_val("gamma_dram") == 1;
// site_dram with both data-movement processors fetching (op.py IhcSite(fetch2=True)): the reader takes the first
// half of this core's fn^T pages, the writer the second half over the other NoC, and the constants page is a copy of
// this core's own in the table (the K cores then read K pages over the DRAM banks instead of one page K times). The
// writer counts its half into this core's own sem_coef before anything else can (the root's multicasts follow every
// core's projection), so the reader's waits on that semaphore are one higher.
constexpr bool fetch2 = get_named_compile_time_arg_val("fetch2") == 1;
constexpr uint32_t own_half = fetch2 ? 1 : 0;
// site_dram with the table as one run per site core in ONE DRAM bank (op.py IhcSite(stream_table=True)): the
// constants page, the core's py pages of the norm's weight (zeros when the table has none) and its fn^T pages, back
// to back, 2 site cores a bank. The reader takes the run as NoC packets of the largest size instead of one
// request per 4 KB page spread over all banks (which bounds the fetch of the paged table: 96 requests a bank).
constexpr bool stream_table = get_named_compile_time_arg_val("stream_table") == 1;
// site_dram, the paged table: when this core's own work is done its reader also fetches ANOTHER site's pages (the
// constants page, the norm's weight pages with gamma_dram, the fn^T pages) to a caller-given L1 address, back to
// back: the data the NEXT site program reads as L1 tensors (op.py IhcSite.chain: the program that follows this
// one in a step finds its site's data resident instead of fetching it on its critical path).
constexpr bool prefetch = get_named_compile_time_arg_val("prefetch") == 1;
// latency breakdown only: every kernel returns at once, which leaves the cost of launching the program on the
// site cores
constexpr bool empty_program = get_named_compile_time_arg_val("empty_program") == 1;
// tests only: leave this core's scratch page (projection, partial sums, mixes, coefficients) in the debug tensor
constexpr bool debug = get_named_compile_time_arg_val("debug") == 1;

// the unsplit form's non-root cores take the coefficient page the root multicast into the mix's first DEST section
// (after batch 0's streams are in) instead of a section of its own; only in the builds of the split site's line
// (the resident sites' and the heads': HY4_IHC_SPLIT / TERMS / NT): the default build's text stays as it was (its
// compute threads are the largest kernel group of the decode programs)
#if defined(HY4_IHC_SPLIT) || defined(HY4_IHC_TERMS) || defined(HY4_IHC_NT)
constexpr bool defer_coef = root_exchange && !low_unpack && (stop_after == 0 || stop_after >= 4);
#else
constexpr bool defer_coef = false;
#endif
constexpr uint32_t xchg_pages = (K + 7) / 8;  // 8 cores' partials per exchange page
constexpr uint32_t PART_BYTES = 512;          // face 1, rows 0..7 of the scratch page
constexpr uint32_t PART_OFFSET = 1024;
constexpr uint32_t STAT_BYTES = 256;  // face 2, rows 4..7 of the scratch page
constexpr uint32_t STAT_OFFSET = 2048 + 256;
constexpr uint32_t stat_pages = (K + 15) / 16;  // 16 cores' sums of y^2 per exchange page
constexpr uint32_t COEF_BYTES = 2048;           // faces 0, 1 of the coefficient page
constexpr uint32_t STAT_FACE_BYTES = 1024;      // face 0 of the statistic page: 1 / RMS(y) of the 8 token rows
constexpr uint32_t ROW_PAGE_BF16 = 2048;        // a rows page as BF16

// The split site (op.py IhcSite.split; ihc_sfpu.hpp "The split site"): two defines, so that a program without them
// is the text it was.
//   HY4_IHC_SPLIT   this program's post-mix + pre-mix + norm read what the program BEFORE left in the chain's range
//                   in place of fn^T (cb_w: 2 px pages of G, then one page of partials): 13 dot products a row with
//                   F, ONE exchange with the root (a face a core; the root answers with the whole coefficient page:
//                   the coefficients and pre'_j s, c s, s), the pre-mix and the norm as one sweep, and the post-mix
//                   of the streams AFTER x is handed over. Needs the resident form, the root exchange, the SFPU
//                   projection, norm_out.
//   HY4_IHC_TERMS   this program's compute kernel goes on, when its own work is done, to leave those terms for the
//                   NEXT site: it waits for one page of cb_tsig (this core's reader: the next site's fn^T pages are
//                   in the chain's range; value 1: after the reader's own prefetch; value 2: after another kernel's
//                   count in the HIGH half of this core's sem_stat, bounded by norm_wait_limit polls: when the bound
//                   runs out the reader adds a code to the root's status word and pushes the page all the same),
//                   then computes A, the Gram and G (kernels/ihc_sfpu.hpp) from cb_tw and packs G and the partials
//                   page over the fn^T pages (cb_tg: the same range).
#ifdef HY4_IHC_SPLIT
constexpr bool split = true;
#else
constexpr bool split = false;
#endif
constexpr uint32_t xchg_n = split ? (K + 3) / 4 : xchg_pages;  // exchange pages the root takes
constexpr uint32_t part_bytes = split ? 1024 : PART_BYTES;     // a core's partial
constexpr uint32_t coef_bytes = split ? 4096 : COEF_BYTES;     // what the root multicasts after the exchange
#ifdef HY4_IHC_TERMS
constexpr uint32_t cb_tw = HY4_IHC_CB_TW;
constexpr uint32_t cb_tg = HY4_IHC_CB_TG;
constexpr uint32_t cb_tsig = HY4_IHC_CB_TSIG;
constexpr uint32_t TERMS_LANDED = 0x10000;  // what the fetching kernel adds to sem_stat (HY4_IHC_TERMS == 2)
#endif
}  // namespace

#if defined(COMPILE_FOR_NCRISC)

namespace {
FORCE_INLINE void present(uint32_t cb, uint32_t pages) {
    cb_reserve_back(cb, pages);
    cb_push_back(cb, pages);
}
}  // namespace

// The site's constants page and this core's fn^T pages from the DRAM tensors of all sites. A template on the
// position of the tensor accessor arguments, so that it is only compiled into a program that has them.
// Runtime args 5..8: address of the fn^T tensor, of the constants tensor, this core's first fn^T page of the site,
// the site's constants page. The constants first (the compute starts with them); fn^T is not needed before the
// projection. gamma_dram: runtime args 9, 10: address of the gamma tensor, this core's first gamma page of the site;
// its py pages are read with fn^T (the norm is the last stage).
// The tail (prefetch). Runtime args from `arg`: the L1 address the pages go to, the other site's first fn^T page of
// this core, its constants page, and with gamma_dram its first gamma page of this core.
template <uint32_t Base>
FORCE_INLINE void prefetch_site(uint32_t arg) {
    constexpr uint32_t w_page = sfpu_proj ? 4096 : 2048;
    constexpr uint32_t w_pages = sfpu_proj ? 4 * px : px;
    constexpr auto w_args = TensorAccessorArgs<Base>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const uint32_t dst = get_arg_val<uint32_t>(arg);
    const auto consts = TensorAccessor(c_args, get_arg_val<uint32_t>(6), 4096);
    noc_async_read(consts.get_noc_addr(get_arg_val<uint32_t>(arg + 2)), dst, 4096);
    if constexpr (gamma_dram) {
        constexpr auto g_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        const auto gammas = TensorAccessor(g_args, get_arg_val<uint32_t>(9), 4096);
        const uint32_t g0 = get_arg_val<uint32_t>(arg + 3);
        for (uint32_t i = 0; i < py; ++i) {
            noc_async_read(gammas.get_noc_addr(g0 + i), dst + (1 + i) * 4096, 4096);
        }
    }
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(5), w_page);
    const uint32_t page0 = get_arg_val<uint32_t>(arg + 1);
    for (uint32_t i = 0; i < w_pages; ++i) {
        noc_async_read(weights.get_noc_addr(page0 + i), dst + (1 + py) * 4096 + i * w_page, w_page);
    }
    noc_async_read_barrier();
}

template <uint32_t Base>
FORCE_INLINE void fetch_site() {
    constexpr uint32_t w_page = sfpu_proj ? 4096 : 2048;
    constexpr uint32_t w_pages = sfpu_proj ? 4 * px : px;
    constexpr auto w_args = TensorAccessorArgs<Base>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto consts = TensorAccessor(c_args, get_arg_val<uint32_t>(6), 4096);
    cb_reserve_back(cb_const, 1);
    noc_async_read(consts.get_noc_addr(get_arg_val<uint32_t>(8)), get_write_ptr(cb_const), 4096);
    noc_async_read_barrier();
    cb_push_back(cb_const, 1);
#ifdef HY4_IHC_FETCH_STAMPS
    // Measurement (op.py IhcSite.fetch_stamps; the define's value is the address of 8 words of a persistent L1
    // buffer on every site core): wall clock, low word, on the data-movement side only. Reader: 0 its start, 1 the
    // constants page landed, 2 this core's fn^T (and gamma) pages landed. Writer: 3 its start, 4 the projection's
    // partial seen, 5 the mix's sum of squares seen, 6 x seen (the norm done), 7 the shard written to the sender.
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS)[1] = get_timestamp_32b();
#endif
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(5), w_page);
    const uint32_t page0 = get_arg_val<uint32_t>(7);
    cb_reserve_back(cb_w, w_tiles);
    const uint32_t dst = get_write_ptr(cb_w);
    constexpr uint32_t mine = fetch2 ? w_pages / 2 : w_pages;  // (fetch2: the writer reads pages mine .. w_pages - 1)
    for (uint32_t i = 0; i < mine; ++i) {
        noc_async_read(weights.get_noc_addr(page0 + i), dst + i * w_page, w_page);
    }
    if constexpr (gamma_dram) {
        constexpr auto g_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
        const auto gammas = TensorAccessor(g_args, get_arg_val<uint32_t>(9), 4096);
        const uint32_t g0 = get_arg_val<uint32_t>(10);
        cb_reserve_back(cb_gamma, py);
        const uint32_t g_dst = get_write_ptr(cb_gamma);
        for (uint32_t i = 0; i < py; ++i) {
            noc_async_read(gammas.get_noc_addr(g0 + i), g_dst + i * 4096, 4096);
        }
    }
    noc_async_read_barrier();
    if constexpr (fetch2) {
        // the writer's half: one count from this core's own writer, after its read barrier
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_coef)), 1);
    }
#ifdef HY4_IHC_FETCH_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS)[2] = get_timestamp_32b();
#endif
    cb_push_back(cb_w, w_tiles);
    if constexpr (gamma_dram) {
        cb_push_back(cb_gamma, py);
    }
}

// The stream form of fetch_site (stream_table). Runtime args 5..7: the table's address, this core's DRAM bank, the
// byte offset of this core's run of the site in that bank: [constants page | py gamma pages | fn^T pages].
FORCE_INLINE void fetch_site_stream() {
    constexpr uint32_t w_page = sfpu_proj ? 4096 : 2048;
    constexpr uint32_t w_pages = sfpu_proj ? 4 * px : px;
    constexpr uint32_t mine = fetch2 ? w_pages / 2 : w_pages;  // (fetch2: the writer reads the rest)
    const uint32_t table = get_arg_val<uint32_t>(5);
    const uint32_t bank = get_arg_val<uint32_t>(6);
    const uint32_t run = get_arg_val<uint32_t>(7);
    cb_reserve_back(cb_const, 1);
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, table + run), get_write_ptr(cb_const), 4096);
    noc_async_read_barrier();
    cb_push_back(cb_const, 1);
#ifdef HY4_IHC_FETCH_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS)[1] = get_timestamp_32b();
#endif
    cb_reserve_back(cb_w, w_tiles);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(bank, table + run + (1 + py) * 4096), get_write_ptr(cb_w), mine * w_page);
    if constexpr (gamma_dram) {
        cb_reserve_back(cb_gamma, py);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, table + run + 4096), get_write_ptr(cb_gamma), py * 4096);
    }
    noc_async_read_barrier();
    if constexpr (fetch2) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_coef)), 1);
    }
#ifdef HY4_IHC_FETCH_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS)[2] = get_timestamp_32b();
#endif
    cb_push_back(cb_w, w_tiles);
    if constexpr (gamma_dram) {
        cb_push_back(cb_gamma, py);
    }
}

void kernel_main() {
    if constexpr (empty_program) {
        return;
    }
#ifdef HY4_IHC_RS_SCALE
    // RS-scale (op.py IhcSite.rs_scale_program): F and the statistic page are L1 tensors, complete at the start
    present(cb_f, py);
    present(cb_stat_in, 1);
    return;
#endif
#ifdef HY4_IHC_CORR
    {
        // corr (op.py IhcSite.corr_program; the DFly2 drafter's correction step, spec 3.4 row "step", WP7): F (TU of
        // the step's prev ids, BF16) and TG (BF16 rows pages in a range of this core's y, where the step's first
        // spread left them) are L1, complete at the start; A and B: this core's rows pages of two DRAM tensors of rows
        // pages (pages k py .. k py + py - 1; the define's value: the bytes of a page) into cb_w and cb_const.
        // Runtime args 0, 1, 2: A's address, B's address, this core's first page.
        present(cb_f, py);
        present(cb_y, py);
        constexpr uint32_t page = HY4_IHC_CORR;
        constexpr auto ab_args = TensorAccessorArgs<0>();
        const auto a = TensorAccessor(ab_args, get_arg_val<uint32_t>(0), page);
        const auto b = TensorAccessor(ab_args, get_arg_val<uint32_t>(1), page);
        const uint32_t first = get_arg_val<uint32_t>(2);
        cb_reserve_back(cb_w, py);
        cb_reserve_back(cb_const, py);
        const uint32_t a_l1 = get_write_ptr(cb_w);
        const uint32_t b_l1 = get_write_ptr(cb_const);
        for (uint32_t p = 0; p < py; ++p) {
            noc_async_read(a.get_noc_addr(first + p), a_l1 + p * page, page);
            noc_async_read(b.get_noc_addr(first + p), b_l1 + p * page, page);
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, py);
        cb_push_back(cb_const, py);
        return;
    }
#endif
    const uint32_t is_root = get_arg_val<uint32_t>(0);
#ifdef HY4_IHC_FETCH_STAMPS
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS)[0] = get_timestamp_32b();
#endif
    if constexpr (probe) {
        present(cb_x, 1);
        present(cb_const, 1);
        return;
    }
    if constexpr (do_pre && !site_dram) {
        present(cb_const, 1);
    }
    if constexpr (do_post) {
        present(cb_coef, 1);
        present(cb_f, py);
    }
    present(cb_x, px);
    if constexpr (do_pre) {
        if constexpr (!sfpu_proj) {
            present(cb_xmm, mm_tiles);
        }
        if constexpr (site_dram && stream_table) {
            fetch_site_stream();
        } else if constexpr (site_dram) {
            fetch_site<0>();
        } else {
            present(cb_w, w_tiles);
        }
        if constexpr (norm_out && stop_after == 0 && split && !gamma_dram) {
            // (resident: the norm's weight is in L1 from the start; the compute loads its first batch before the
            // coefficient page arrives)
            present(cb_gamma, py);
        }
        if constexpr (stop_after == 0 || stop_after >= 3) {
            if (!root_exchange || is_root) {
                cb_reserve_back(cb_xchg, xchg_n);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_part)), K);
                cb_push_back(cb_xchg, xchg_n);
            }
            if constexpr (root_exchange && K > 1) {
                if (is_root) {
                    // runtime args 1..4: the site cores' rectangle (noc x, y of its first and last core)
                    cb_wait_front(cb_coef_out, 1);
                    const uint32_t page = get_read_ptr(cb_coef_out);  // same address on every site core
                    const uint32_t xs = get_arg_val<uint32_t>(1);
                    const uint32_t ys = get_arg_val<uint32_t>(2);
                    const uint32_t xe = get_arg_val<uint32_t>(3);
                    const uint32_t ye = get_arg_val<uint32_t>(4);
                    noc_async_write_multicast(page, get_noc_multicast_addr(xs, ys, xe, ye, page), coef_bytes, K - 1);
                    noc_async_write_barrier();
                    noc_semaphore_inc_multicast(
                        get_noc_multicast_addr(xs, ys, xe, ye, get_semaphore(sem_coef)), 1, K - 1);
                    noc_async_atomic_barrier();
                } else {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_coef)), 1 + own_half);
                    present(cb_coef2, 1);
                }
            }
        }
        if constexpr (stop_after == 0 && !split) {
            if (is_root) {
                cb_reserve_back(cb_xchg2, stat_pages);
#if defined(HY4_IHC_TERMS) && HY4_IHC_TERMS == 2
                // (the high half of the word is the fetching kernel's count: the K sums are the low half)
                {
                    volatile tt_l1_ptr uint32_t* sem =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stat));
                    do {
                        invalidate_l1_cache();
                    } while ((sem[0] & 0xFFFF) < K);
                }
#else
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stat)), K);
#endif
                cb_push_back(cb_xchg2, stat_pages);
            }
        }
        if constexpr (norm_out && stop_after == 0 && !split) {
            if constexpr (!gamma_dram) {
                present(cb_gamma, py);
            }
            if (is_root) {
                cb_wait_front(cb_stat, 1);  // the root's compute packed 1 / RMS(y)
                if constexpr (K > 1) {
                    const uint32_t page = get_read_ptr(cb_stat);  // same address on every site core
                    const uint32_t xs = get_arg_val<uint32_t>(1);
                    const uint32_t ys = get_arg_val<uint32_t>(2);
                    const uint32_t xe = get_arg_val<uint32_t>(3);
                    const uint32_t ye = get_arg_val<uint32_t>(4);
                    noc_async_write_multicast(
                        page, get_noc_multicast_addr(xs, ys, xe, ye, page), STAT_FACE_BYTES, K - 1);
                    noc_async_write_barrier();
                    noc_semaphore_inc_multicast(
                        get_noc_multicast_addr(xs, ys, xe, ye, get_semaphore(sem_coef)), 1, K - 1);
                    noc_async_atomic_barrier();
                }
            } else {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_coef)), 2 + own_half);
            }
            present(cb_stat_in, 1);
        }
        if constexpr (prefetch && site_dram && !stream_table) {
            // (behind this core's last hand-over to its compute kernel: nothing of this site waits for it)
            prefetch_site<0>(gamma_dram ? 11 : 9);
        }
#ifdef HY4_IHC_RS_STAT
        // RS-stat (see the compute kernel): the root takes the K cores' sums of x^2, a second round of sem_stat and
        // cb_xchg2 behind the statistic of y (whose pages its compute has consumed before any core can send these:
        // a core sends behind its norm, which waits for the statistic the root derived from them)
        if (is_root) {
            cb_reserve_back(cb_xchg2, stat_pages);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stat)), 2 * K);
            cb_push_back(cb_xchg2, stat_pages);
        }
#endif
#ifdef HY4_IHC_TERMS
#if HY4_IHC_TERMS == 2
        {
            // the next site's pages are another kernel's to bring: its count in the high half of this core's
            // sem_stat. Runtime arg 5 (the resident form has no site arguments): the status word on the root core.
            volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stat));
            bool landed = false;
            for (uint32_t polls = 0; polls < norm_wait_limit && !landed; ++polls) {
                invalidate_l1_cache();
                landed = sem[0] >= TERMS_LANDED;
            }
            if (!landed) {
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(5)),
                    0xC7u << 24);
                noc_async_atomic_barrier();
            }
        }
#endif
        present(cb_tsig, 1);
#endif
    }
}

#elif defined(COMPILE_FOR_BRISC)

// fetch2: the second half of this core's fn^T pages of the site, into the place the reader reserved for them in cb_w
// (a buffer of the program: both processors see it at its start address before anything is pushed), then one count
// into this core's own sem_coef, which the reader waits for before it pushes the buffer. A template on the position
// of the tensor accessor arguments, as the reader's. Runtime args `arg`, `arg + 1`: the address of the fn^T tensor,
// this core's first fn^T page of the site.
template <uint32_t Base>
FORCE_INLINE void fetch_half(uint32_t arg) {
    constexpr uint32_t w_page = sfpu_proj ? 4096 : 2048;
    constexpr uint32_t w_pages = sfpu_proj ? 4 * px : px;
    constexpr auto w_args = TensorAccessorArgs<Base>();
    const auto weights = TensorAccessor(w_args, get_arg_val<uint32_t>(arg), w_page);
    const uint32_t page0 = get_arg_val<uint32_t>(arg + 1);
    const uint32_t dst = get_write_ptr(cb_w);
    for (uint32_t i = w_pages / 2; i < w_pages; ++i) {
        noc_async_read(weights.get_noc_addr(page0 + i), dst + i * w_page, w_page);
    }
    noc_async_read_barrier();
    noc_semaphore_inc(get_noc_addr(get_semaphore(sem_coef)), 1);
    noc_async_atomic_barrier();
}

void kernel_main() {
#ifdef HY4_IHC_RS_SCALE
    {
        // RS-scale: this core's scaled rows pages (cb_xn, from its compute) into the output tensor, an interleaved
        // tensor of rows pages in the site's layout: core k's are pages k py .. k py + py - 1. The define's value: the
        // bytes of a page. Runtime args 0, 1: the tensor's address, this core's first page.
        constexpr uint32_t page = HY4_IHC_RS_SCALE;
        constexpr auto out_args = TensorAccessorArgs<0>();
        const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0), page);
        const uint32_t first = get_arg_val<uint32_t>(1);
        cb_wait_front(cb_xn, py);
        const uint32_t src = get_read_ptr(cb_xn);
        for (uint32_t b = 0; b < py; ++b) {
            noc_async_write(src + b * page, out.get_noc_addr(first + b), page);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_xn, py);
        return;
    }
#endif
#ifdef HY4_IHC_CORR
    {
        // corr: this core's py BF16 rows pages of m (cb_xn, from its compute) to its place in the sender core's staging
        // (the norm_out hand-over: the bytes of the [8, C / K] slice as [8, 32] row tiles), then a count in the gather
        // word on site core 0; site core 0, once all K are counted (bounded: norm_wait_limit polls), takes them off
        // and makes the broadcast's op ready (the op's bit added to the ready word on the sender core). A wait that ran
        // out leaves 0xC5 << 24 | the count in the status word on site core 0 and makes the op ready all the same.
        // Runtime args: 0 this core's index, 1 the sender core NoC x | y << 16, 2 this core's place in the staging,
        // 3 the sender's ready word, 4 the op's ready bit, 5 the gather word, 6 the status word, 7 site core 0's
        // NoC x | y << 16.
        const uint32_t index = get_arg_val<uint32_t>(0);
        const uint32_t sender = get_arg_val<uint32_t>(1);
        const uint32_t sx = sender & 0xFFFF;
        const uint32_t sy = sender >> 16;
        const uint32_t gather = get_arg_val<uint32_t>(5);
        const uint32_t root = get_arg_val<uint32_t>(7);
        cb_wait_front(cb_xn, py);
        noc_async_write(get_read_ptr(cb_xn), get_noc_addr(sx, sy, get_arg_val<uint32_t>(2)), py * ROW_PAGE_BF16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root & 0xFFFF, root >> 16, gather), 1);
        noc_async_atomic_barrier();
        cb_pop_front(cb_xn, py);
        if (index == 0) {
            volatile tt_l1_ptr uint32_t* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather);
            uint32_t seen = 0;
            bool all = false;
            for (uint32_t polls = 0; polls < norm_wait_limit && !all; ++polls) {
                invalidate_l1_cache();
                seen = gathered[0];
                all = seen >= K;
            }
            if (all) {
                noc_semaphore_inc(get_noc_addr(gather), 0u - K);  // taken off: zero again for the next launch
            } else {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6))[0] =
                    (0xC5u << 24) | (seen & 0xFFFFFF);
            }
            noc_semaphore_inc(get_noc_addr(sx, sy, get_arg_val<uint32_t>(3)), get_arg_val<uint32_t>(4));
            noc_async_atomic_barrier();
        }
        return;
    }
#endif
    [[maybe_unused]] const uint32_t started = norm_out ? get_timestamp_32b() : 0;
    if constexpr (fetch2 && site_dram && do_pre && !probe && !empty_program) {
        // runtime args behind the norm's (3 + 2 K, then 7 with norm_out, 2 more with row blocks)
#ifdef HY4_IHC_ROW_BLOCK
        constexpr uint32_t block_args = 2;
#else
        constexpr uint32_t block_args = 0;
#endif
#ifdef HY4_IHC_READY2
        constexpr uint32_t ready2_args = 3;  // (op.py NormOut.sender2: the second sender core, its ready word, its bit)
#else
        constexpr uint32_t ready2_args = 0;
#endif
        constexpr uint32_t arg = 3 + 2 * K + (norm_out ? 7 + block_args + ready2_args : 0);
        if constexpr (stream_table) {
            // the second half of the fn^T pages of this core's run (reader: fetch_site_stream); three arguments: the
            // table's address, the bank, the run's offset
            constexpr uint32_t w_page = sfpu_proj ? 4096 : 2048;
            constexpr uint32_t w_pages = sfpu_proj ? 4 * px : px;
            constexpr uint32_t mine = w_pages / 2;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    get_arg_val<uint32_t>(arg + 1),
                    get_arg_val<uint32_t>(arg) + get_arg_val<uint32_t>(arg + 2) + (1 + py) * 4096 + mine * w_page),
                get_write_ptr(cb_w) + mine * w_page,
                (w_pages - mine) * w_page);
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(get_semaphore(sem_coef)), 1);
            noc_async_atomic_barrier();
        } else {
            fetch_half<0>(arg);
        }
    }
    if constexpr (do_pre && !probe && !empty_program && (stop_after == 0 || stop_after >= 3)) {
        // runtime args: [index of this core, root noc x, root noc y, (noc x, noc y) of every site core]
        const uint32_t index = get_arg_val<uint32_t>(0);
#ifdef HY4_IHC_FETCH_STAMPS
        volatile tt_l1_ptr uint32_t* fetch_stamps =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_IHC_FETCH_STAMPS);
        fetch_stamps[3] = started;
#endif
        {
            cb_wait_front(cb_part, 1);
#ifdef HY4_IHC_FETCH_STAMPS
            fetch_stamps[4] = get_timestamp_32b();
#endif
            const uint32_t src = get_read_ptr(cb_part) + PART_OFFSET;
            const uint32_t dst = get_write_ptr(cb_xchg) + index * part_bytes;  // same address on every site core
            const uint32_t sem = get_semaphore(sem_part);
            if constexpr (root_exchange) {
                const uint32_t rx = get_arg_val<uint32_t>(1);
                const uint32_t ry = get_arg_val<uint32_t>(2);
                noc_async_write(src, get_noc_addr(rx, ry, dst), part_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(rx, ry, sem), 1);
            } else {
                for (uint32_t c = 0; c < K; ++c) {
                    noc_async_write(
                        src,
                        get_noc_addr(get_arg_val<uint32_t>(3 + 2 * c), get_arg_val<uint32_t>(4 + 2 * c), dst),
                        PART_BYTES);
                }
                noc_async_write_barrier();
                for (uint32_t c = 0; c < K; ++c) {
                    noc_semaphore_inc(
                        get_noc_addr(get_arg_val<uint32_t>(3 + 2 * c), get_arg_val<uint32_t>(4 + 2 * c), sem), 1);
                }
            }
            noc_async_atomic_barrier();
            cb_pop_front(cb_part, 1);
        }
        if constexpr (stop_after == 0 && !split) {
            cb_wait_front(cb_part, 1);
#ifdef HY4_IHC_FETCH_STAMPS
            fetch_stamps[5] = get_timestamp_32b();
#endif
            const uint32_t src = get_read_ptr(cb_part) + STAT_OFFSET;
            const uint32_t dst = get_write_ptr(cb_xchg2) + index * STAT_BYTES;
            const uint32_t rx = get_arg_val<uint32_t>(1);
            const uint32_t ry = get_arg_val<uint32_t>(2);
            noc_async_write(src, get_noc_addr(rx, ry, dst), STAT_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem_stat)), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_part, 1);
        }
        if constexpr (norm_out && stop_after == 0) {
            // runtime args from 3 + 2 K: sender core NoC x | y << 16, this core's place in its staging, the sender's
            // ready word, the op's ready bit, the gather word (on the root core), the status word (on the root core),
            // where the root core leaves two stamps (0: nowhere)
            constexpr uint32_t base = 3 + 2 * K;
            const uint32_t sender = get_arg_val<uint32_t>(base);
            const uint32_t sx = sender & 0xFFFF;
            const uint32_t sy = sender >> 16;
            const uint32_t rx = get_arg_val<uint32_t>(1);
            const uint32_t ry = get_arg_val<uint32_t>(2);
            const uint32_t gather = get_arg_val<uint32_t>(base + 4);
            cb_wait_front(cb_xn, py);
#ifdef HY4_IHC_FETCH_STAMPS
            fetch_stamps[6] = get_timestamp_32b();
#endif
#ifdef HY4_IHC_ROW_BLOCK
            // Row blocks (op.py NormOut.block; the define's value is this site's block): a pass of 16 token rows is
            // two sites side by side, each with 8 rows on its own cores. The staging holds [16, 32] row tiles: a
            // tile is two faces of [16, 16] (1,024 B), a face the two blocks' [8, 16] halves in turn (256 B each).
            // A rows page of this core is 4 [8, 32] tiles of 2 halves: each half goes to its place by a write of
            // its own. Two more runtime args: the core that gathers (site core 0 of block 0), how many it waits
            // for (the cores of all blocks); every core of every block counts itself there, and that core alone
            // makes the op ready.
            const uint32_t gather_core = get_arg_val<uint32_t>(base + 7);
            const uint32_t gather_need = get_arg_val<uint32_t>(base + 8);
            {
                constexpr uint32_t HALF = 256;  // [8, 16] BF16
                const uint32_t src = get_read_ptr(cb_xn);
                const uint32_t dst = get_arg_val<uint32_t>(base + 1) + HY4_IHC_ROW_BLOCK * HALF;
                for (uint32_t t = 0; t < 4 * py; ++t) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_write(
                            src + (2 * t + h) * HALF, get_noc_addr(sx, sy, dst + (2 * t + h) * 2 * HALF), HALF);
                    }
                }
            }
            noc_async_write_barrier();
#ifdef HY4_IHC_FETCH_STAMPS
            fetch_stamps[7] = get_timestamp_32b();
#endif
            noc_semaphore_inc(get_noc_addr(gather_core & 0xFFFF, gather_core >> 16, gather), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_xn, py);
            if (index == 0 && HY4_IHC_ROW_BLOCK == 0) {
                volatile tt_l1_ptr uint32_t* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather);
                uint32_t seen = 0;
                bool all = false;
                for (uint32_t polls = 0; polls < norm_wait_limit && !all; ++polls) {
                    invalidate_l1_cache();
                    seen = gathered[0];
                    all = seen >= gather_need;
                }
                if (all) {
                    noc_semaphore_inc(get_noc_addr(gather), 0u - gather_need);
                } else {
#else
            noc_async_write(
                get_read_ptr(cb_xn), get_noc_addr(sx, sy, get_arg_val<uint32_t>(base + 1)), py * ROW_PAGE_BF16);
#ifdef HY4_IHC_OWN_HUB
            // (op.py NormOut.own_hub: this chip's own copy of x is the site cores' to write: the same shard into the
            // hub's x buffer on this chip; three more runtime args: the hub core NoC x | y << 16, this core's place in
            // its x buffer, the word site core 0 counts the copy in. Both writes are acknowledged before the core
            // counts itself in the gather word.)
            {
                const uint32_t own = get_arg_val<uint32_t>(base + 7);
                noc_async_write(
                    get_read_ptr(cb_xn),
                    get_noc_addr(own & 0xFFFF, own >> 16, get_arg_val<uint32_t>(base + 8)),
                    py * ROW_PAGE_BF16);
            }
#endif
            noc_async_write_barrier();
#ifdef HY4_IHC_FETCH_STAMPS
            fetch_stamps[7] = get_timestamp_32b();
#endif
            noc_semaphore_inc(get_noc_addr(rx, ry, gather), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_xn, py);
#ifdef HY4_IHC_DEAD
            // (op.py program(dead=): this core's resident data are dead from here on: its compute kernel read the
            // norm's weight last, for the x just written. A count in semaphore HY4_IHC_DEAD of the core that waits
            // to write the NEXT entry over them (fused/layer_mlp site_fetch.cpp HY4_SITE_FETCH_WAIT); that core,
            // NoC x | y << 16, is runtime arg HY4_IHC_DEAD_ARG, the last.)
            {
                const uint32_t to = get_arg_val<uint32_t>(HY4_IHC_DEAD_ARG);
                noc_semaphore_inc(get_noc_addr(to & 0xFFFF, to >> 16, get_semaphore(HY4_IHC_DEAD)), 1);
                noc_async_atomic_barrier();
            }
#endif
            if (index == 0) {
                volatile tt_l1_ptr uint32_t* gathered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather);
                uint32_t seen = 0;
                bool all = false;
                for (uint32_t polls = 0; polls < norm_wait_limit && !all; ++polls) {
                    invalidate_l1_cache();
                    seen = gathered[0];
                    all = seen >= K;
                }
                if (all) {
                    noc_semaphore_inc(get_noc_addr(gather), 0u - K);  // taken off: zero again for the next launch
                } else {
#endif
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(base + 5))[0] =
                        (0xC5u << 24) | (seen & 0xFFFFFF);
                }
                noc_semaphore_inc(
                    get_noc_addr(sx, sy, get_arg_val<uint32_t>(base + 2)), get_arg_val<uint32_t>(base + 3));
#ifdef HY4_IHC_OWN_HUB
                // (the own copy is whole: every core's shard was acknowledged before its gather count; as the op is
                // made ready when the wait for the counts ran out, so is the copy counted)
                {
                    const uint32_t own = get_arg_val<uint32_t>(base + 7);
                    noc_semaphore_inc(get_noc_addr(own & 0xFFFF, own >> 16, get_arg_val<uint32_t>(base + 9)), 1);
                }
#endif
#ifdef HY4_IHC_READY2
                // (op.py NormOut.sender2: the broadcast over the fabric's two links: the cores of the second half wrote
                // their shards into the second sender core's staging; its op is made ready with the first's)
                {
                    const uint32_t s2 = get_arg_val<uint32_t>(base + 7);
                    noc_semaphore_inc(
                        get_noc_addr(s2 & 0xFFFF, s2 >> 16, get_arg_val<uint32_t>(base + 8)),
                        get_arg_val<uint32_t>(base + 9));
                }
#endif
                noc_async_atomic_barrier();
                // measurement: this kernel's start and the moment the op was made ready (wall clock, low words)
                const uint32_t stamps = get_arg_val<uint32_t>(base + 6);
                if (stamps != 0) {
                    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stamps);
                    t[0] = started;
                    t[1] = get_timestamp_32b();
                }
            }
        }
#ifdef HY4_IHC_RS_STAT
        if constexpr (norm_out && stop_after == 0) {
            // RS-stat, behind this core's hand-over of x (nothing of x waits for it): this core's lane sums of x^2
            // to the root as its sum of y^2 went; the root's writer then takes the 8 scalars its compute packed
            // (face 0 of a cb_part page) and writes them into FACE 1 of the statistic page of every site core (the
            // define's value: the runtime arg with that page's L1 address, the same on every site core), where an
            // RS-scale program reads them. Face 0 (1 / RMS(y)) is not touched; every site core read its statistic
            // page before it sent its sum, so no core reads that page while the root writes it.
            const uint32_t rx = get_arg_val<uint32_t>(1);
            const uint32_t ry = get_arg_val<uint32_t>(2);
            cb_wait_front(cb_part, 1);
            noc_async_write(
                get_read_ptr(cb_part) + STAT_OFFSET,
                get_noc_addr(rx, ry, get_write_ptr(cb_xchg2) + index * STAT_BYTES),
                STAT_BYTES);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem_stat)), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_part, 1);
            if (index == 0) {
                const uint32_t to = get_arg_val<uint32_t>(HY4_IHC_RS_STAT) + STAT_FACE_BYTES;
                cb_wait_front(cb_part, 1);
                const uint32_t src = get_read_ptr(cb_part);
                noc_async_write(src, get_noc_addr(to), STAT_FACE_BYTES);
                if constexpr (K > 1) {
                    // the site's rectangle: its first and its last core (runtime args 3, 4 and 3 + 2 (K - 1), ..)
                    const uint32_t xs = get_arg_val<uint32_t>(3);
                    const uint32_t ys = get_arg_val<uint32_t>(4);
                    const uint32_t xe = get_arg_val<uint32_t>(3 + 2 * (K - 1));
                    const uint32_t ye = get_arg_val<uint32_t>(4 + 2 * (K - 1));
                    // this writer's NOC is NOC 1 (the reader's multicasts above are NOC 0): NOC 1 takes the
                    // rectangle end corner first; with the corners ascending its multicast stalls the sender
                    // (moe/kernels/moe_dm.hpp grid_mcast_addr)
                    const uint64_t dst = noc_index == 0 ? get_noc_multicast_addr(xs, ys, xe, ye, to)
                                                        : get_noc_multicast_addr(xe, ye, xs, ys, to);
                    noc_async_write_multicast(src, dst, STAT_FACE_BYTES, K - 1);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_part, 1);
            }
        }
#endif
    }
}

#else  // TRISC

// One SFPU sweep addressed from DEST slot 0 (the sweeps address every slot themselves).
#define IHC_SFPU(...) MATH((_llk_math_eltwise_unary_sfpu_params_(__VA_ARGS__, 0, VectorMode::RC_custom)))
// Hand DEST back to the math thread without clearing it: the coefficient and constant pages and the running sums
// live there for the whole program.
#define IHC_RELEASE() PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()))

// HY4_IHC_NT (op.py IhcSite.split_os with "n"; a split site's and a tail's builds only): the LLK glue of the unpack
// and pack threads (a page in, a page out, a change of the operand's format, the unpacker's program) as functions
// that are NOT inlined at each of their 40 call sites, in a build that stays -O3: what -Os buys in bytes without
// what it costs elsewhere. The math thread's side of the same calls (the datacopy) follows.
#ifdef HY4_IHC_NT
namespace {
__attribute__((noinline, noclone)) void nt_copy_tile(uint32_t cb, uint32_t tile, uint32_t slot) {
    copy_tile(cb, tile, slot);
}
template <bool out_of_order_output = false>
__attribute__((noinline, noclone)) void nt_pack_tile(uint32_t slot, uint32_t cb, uint32_t index = 0) {
    pack_tile<out_of_order_output>(slot, cb, index);
}
}  // namespace
#define copy_tile nt_copy_tile
#define pack_tile nt_pack_tile
#define IHC_ALWI __attribute__((noinline, noclone))
#else
#define IHC_ALWI ALWI
#endif

#ifdef TRISC_UNPACK
namespace ihc_unpack {
// The unpacker program of an fp32 page going straight to DEST is one UNPACR per face, each stepping the L1 side and
// the DEST side by one face (llk_unpack_A.h, unpack_srca_to_dest). A page is 4 faces; consecutive pages in L1 and
// consecutive DEST slots are consecutive faces on both sides, so `faces` = 16 moves 4 pages in one run.
inline void program(uint32_t faces) {
    static constexpr uint32_t unpack_face =
        TT_OP_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    ckernel::ckernel_template tmp(faces, 1, unpack_face);
    tmp.program();
}

// Run the programmed unpack from page `tile_index` of `operand` (the DEST slot comes from the math thread).
inline void run(uint32_t operand, uint32_t tile_index) {
    const uint32_t id = get_operand_id(operand);
    const uint32_t address =
        get_local_cb_interface(id).fifo_rd_ptr - 1 + get_local_cb_interface(id).fifo_page_size * tile_index;
    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        address, unpack_src_format[id], unpack_dst_format[id]);
}
}  // namespace ihc_unpack
#endif

namespace {
#if defined(HY4_IHC_SPLIT) || defined(HY4_IHC_TERMS) || defined(HY4_IHC_NT)
// 4 consecutive fp32 pages of `cb` from page `first` into DEST slots 0..3 (the unpacker programmed for 4 pages).
IHC_ALWI void copy_block(uint32_t cb, uint32_t first) {
    UNPACK((ihc_unpack::run(cb, first)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        0, cb)));
}
#endif

// The 4 streams pages of batch b into DEST slots 0..3.
IHC_ALWI void copy_streams(uint32_t b) {
#ifdef HY4_IHC_NT
    // (one text with copy_block: block_unpack is a condition of these builds)
    copy_block(cb_x, 4 * b);
    return;
#endif
    if constexpr (block_unpack) {
        UNPACK((ihc_unpack::run(cb_x, 4 * b)));
        MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
            0, cb_x)));
    } else {
        for (uint32_t k = 0; k < 4; ++k) {
            copy_tile(cb_x, 4 * b + k, k);
        }
    }
}

// The unpacker program for copy_streams / for single pages (copy_tile).
IHC_ALWI void unpack_pages(uint32_t pages) {
    if constexpr (block_unpack) {
        UNPACK((ihc_unpack::program(4 * pages)));
    }
}

// A page CB as the source of copy_tile (fp32 pages go straight to DEST, BF16 ones through SrcA).
IHC_ALWI void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}

ALWI void sfpu_setup() { MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>())); }

// One page of `cb` into DEST slot `slot` (4..7): straight there, or through slot `via` (0..3) with low_unpack.
template <int SLOT_TO, int VIA>
ALWI void copy_page_to(uint32_t cb, uint32_t tile) {
    if constexpr (low_unpack) {
        copy_tile(cb, tile, VIA);
        IHC_SFPU(ihc::copy_page<VIA, SLOT_TO>);
    } else {
        copy_tile(cb, tile, SLOT_TO);
    }
}

#if defined(HY4_IHC_PAD) && defined(TRISC_PACK)
// op.py IhcSite.pads: bytes that do nothing, so that this program's entry in the launch ring has the size its
// neighbours' have (equal entries of P1, P2 and the MLP program rotate through the ring's two places without a
// launch stalled on the program before: goal50/p1b/NOTES.md section 8).
__attribute__((used, section(".text"))) const uint8_t hy4_ihc_pad[HY4_IHC_PAD] = {1};
#endif
#ifdef HY4_IHC_SPLIT
// The four sweeps of a half batch's G pages against F, as one text for both halves.
__attribute__((noinline)) void gf_sweeps() {
    IHC_SFPU(ihc::gf_page<0>);
    IHC_SFPU(ihc::gf_page<1>);
    IHC_SFPU(ihc::gf_page<2>);
    IHC_SFPU(ihc::gf_page<3>);
}
#endif
#ifdef HY4_IHC_TERMS
// The four projection sweeps of one streams page, as one text for the site's own projection and its tail's.
__attribute__((noinline)) void proj_terms_sweeps() {
    IHC_SFPU(ihc::proj_terms<0>);
    IHC_SFPU(ihc::proj_terms<1>);
    IHC_SFPU(ihc::proj_terms<2>);
    IHC_SFPU(ihc::proj_terms<3>);
}
#endif

// An empty DEST section: gives the packer the section the math thread just committed.
IHC_ALWI void pack_page(uint32_t slot, uint32_t cb) {
    cb_reserve_back(cb, 1);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(slot, cb);
    IHC_RELEASE();
    cb_push_back(cb, 1);
}
}  // namespace

void kernel_main() {
    if constexpr (empty_program) {
        return;
    }
#ifdef HY4_IHC_RS_SCALE
    {
        // ---- RS-scale (the DFly2 drafter's row scalar, spec 3.4): F[r, :] *= s[r] on this core's rows pages, fp32
        // in the SFPU, packed in the output's format for the writer. s: face 1 of this core's statistic page, where
        // the root's RS-stat left it (a program before this one; nothing between writes the page).
        compute_kernel_hw_startup(cb_f, cb_xn);
        cb_wait_front(cb_stat_in, 1);
        cb_wait_front(cb_f, py);
        cb_reserve_back(cb_xn, py);
        sfpu_setup();
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            if (b == 0) {
                copy_from(cb_stat_in);
                copy_tile(cb_stat_in, 0, 5);  // stays in DEST for the other pages
            }
            copy_from(cb_f);
            copy_tile(cb_f, b, 4);
            IHC_SFPU(ihc::rs_scale_rows<0>);
            IHC_SFPU(ihc::rs_scale_rows<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_xn);
            pack_tile<true>(4, cb_xn, b);
            IHC_RELEASE();
        }
        cb_push_back(cb_xn, py);
        cb_pop_front(cb_f, py);
        cb_pop_front(cb_stat_in, 1);
        return;
    }
#endif
#ifdef HY4_IHC_CORR
    {
        // ---- corr (the DFly2 drafter's correction step, spec 3.4 row "step", WP7): m = silu(TG + A) * (TU + B) on
        // this core's rows pages, fp32 in the SFPU (DEST slots 4 TG, 5 A, 6 TU, 7 B; the result in slot 4), packed as
        // BF16 for the writer's hand-over. Elementwise: the rows page's layout is the same in all four.
        compute_kernel_hw_startup(cb_f, cb_xn);
        cb_wait_front(cb_y, py);
        cb_wait_front(cb_w, py);
        cb_wait_front(cb_f, py);
        cb_wait_front(cb_const, py);
        cb_reserve_back(cb_xn, py);
        sfpu_setup();
        MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));  // (the sigmoid's reciprocal: Prgm0 = 2)
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            copy_from(cb_y);
            copy_tile(cb_y, b, 4);
            copy_from(cb_w);
            copy_tile(cb_w, b, 5);
            copy_from(cb_f);
            copy_tile(cb_f, b, 6);
            copy_from(cb_const);
            copy_tile(cb_const, b, 7);
            IHC_SFPU(ihc::corr_rows);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_xn);
            pack_tile<true>(4, cb_xn, b);
            IHC_RELEASE();
        }
        cb_push_back(cb_xn, py);
        cb_pop_front(cb_y, py);
        cb_pop_front(cb_w, py);
        cb_pop_front(cb_f, py);
        cb_pop_front(cb_const, py);
        return;
    }
#endif
    const uint32_t is_root = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_x, cb_xout);

    if constexpr (probe) {
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_const, 1);
        tile_regs_acquire();
        copy_from(cb_x);
        copy_tile(cb_x, 0, 0);
        copy_tile(cb_const, 0, 7);
        sfpu_setup();
        IHC_SFPU(ihc::probe_cells);
        MATH((ckernel::sfpu::sqrt_init<false>()));
        IHC_SFPU(ihc::probe_rsqrt);
        MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
        IHC_SFPU(ihc::probe_sigmoid);
        tile_regs_commit();
        pack_page(6, cb_coef_out);
        // second section: DEST slot 6 must still hold what the first one left
        tile_regs_acquire();
        IHC_SFPU(ihc::probe_persist);
        tile_regs_commit();
        pack_page(1, cb_stat);
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_const, 1);
        return;
    }

    // ---- constants, post coefficients, zeroed running sums
    cb_wait_front(cb_x, px);
    if constexpr (do_pre) {
        cb_wait_front(cb_const, 1);
    }
    if constexpr (do_post) {
        cb_wait_front(cb_coef, 1);
        cb_wait_front(cb_f, py);
    }
    sfpu_setup();
    tile_regs_acquire();
    copy_from(cb_x);
    if constexpr (do_pre) {
        copy_page_to<7, 0>(cb_const, 0);
    }
    if constexpr (do_post) {
        copy_page_to<6, 0>(cb_coef, 0);
    }
    IHC_SFPU(ihc::zero_state);
    tile_regs_commit();
    tile_regs_wait();
    IHC_RELEASE();
    if constexpr (do_post) {
        cb_pop_front(cb_coef, 1);
    }

#ifdef HY4_IHC_SPLIT
    // ---- the split site (see the namespace's note and ihc_sfpu.hpp): the 13 dot products with F, one exchange, the
    // pre-mix and the norm as one sweep, then the post-mix of the streams. Waits: cb_w, cb_gamma, cb_f, cb_x, the
    // coefficient and constants pages: this core's reader, unconditionally at its start (cb_gamma: after the
    // exchange); cb_xchg / cb_coef2: as in the unsplit form; nothing waits for the second exchange.
    {
        cb_wait_front(cb_w, w_tiles);
        tile_regs_acquire();
        // the partials page the program before left behind G, into the scratch slot
        unpack_pages(1);
        copy_tile(cb_w, 2 * px, 5);
        IHC_SFPU(ihc::zero_xf);
        for (uint32_t b = 0; b < py; ++b) {
            if constexpr (f_fp32) {
                unpack_pages(1);
            } else {
                copy_from(cb_f);
            }
            copy_tile(cb_f, b, 4);
            if constexpr (!f_fp32) {
                copy_from(cb_x);
            }
            unpack_pages(4);
            copy_streams(b);
            IHC_SFPU(ihc::xf_rows<0>);
            IHC_SFPU(ihc::xf_rows<1>);
            // the 8 G pages of the batch, 4 at a time: streams pages 4 b + 2 r, 4 b + 2 r + 1, both row groups
            copy_block(cb_w, 8 * b);
            gf_sweeps();
            copy_block(cb_w, 8 * b + 4);
            IHC_SFPU(ihc::f_upper);
            gf_sweeps();
        }
        // this core's partial: the tail's A and Gram with the products with F added on their lanes
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2, 8, ihc::U_PART, ihc::U_PART>);
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2 + 8, 8, ihc::U_PART + 4, ihc::U_PART + 4>);
        IHC_SFPU(ihc::lanes_of<ihc::U_XF, 5, ihc::U_PART + 3, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_XF + 16, 5, ihc::U_PART + 7, -1>);
        IHC_SFPU(ihc::save_post);
        tile_regs_commit();
        pack_page(5, cb_part);
        cb_pop_front(cb_w, w_tiles);

        if (is_root) {
            cb_wait_front(cb_xchg, xchg_n);
            tile_regs_acquire();
            copy_from(cb_xchg);
            if constexpr (block_unpack && !low_unpack && xchg_n <= 4) {
                // (the exchange pages in one unpacker run: consecutive fp32 pages into slots 0..xchg_n - 1)
                unpack_pages(xchg_n);
                copy_block(cb_xchg, 0);
            } else {
                for (uint32_t i = 0; i < xchg_n; ++i) {
                    copy_tile(cb_xchg, i, i);
                }
            }
            IHC_SFPU(ihc::split_sum<K, 0>);
            IHC_SFPU(ihc::split_sum<K, 1>);
            MATH((ckernel::sfpu::sqrt_init<false>()));
            IHC_SFPU(ihc::split_norm<0>);
            IHC_SFPU(ihc::split_norm<1>);
            MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
            IHC_SFPU(ihc::param_sigmoid);
            IHC_SFPU(ihc::param_broadcast);
            MATH((ckernel::sfpu::sqrt_init<false>()));
            IHC_SFPU(ihc::split_stat<0>);
            IHC_SFPU(ihc::split_stat<1>);
            tile_regs_commit();
            pack_page(6, cb_coef_out);
            cb_pop_front(cb_xchg, xchg_n);
        }

        // x = (sum_j (pre'_j s) stream j + (c s) F) * gamma, packed as BF16: what the layer broadcasts. A core other
        // than the root loads its first batch (F, gamma, streams) before it waits for the coefficient page the root
        // multicast, and takes that page into slot 6 in the same DEST section.
        cb_wait_front(cb_gamma, py);
        cb_reserve_back(cb_xn, py);
        sfpu_setup();
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            if constexpr (f_fp32) {
                copy_from(cb_x);
                unpack_pages(1);
            } else {
                copy_from(cb_f);
            }
            copy_tile(cb_f, b, 4);
            if constexpr (!f_fp32) {
                copy_from(cb_x);
            }
            unpack_pages(1);
            copy_tile(cb_gamma, b, 5);
            unpack_pages(4);
            copy_streams(b);
            if (b == 0 && !is_root) {
                cb_wait_front(cb_coef2, 1);
                copy_from(cb_coef2);
                copy_tile(cb_coef2, 0, 6);
                cb_pop_front(cb_coef2, 1);
            }
            IHC_SFPU(ihc::xn_rows<0>);
            IHC_SFPU(ihc::xn_rows<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_xn);
            pack_tile<true>(4, cb_xn, b);
            IHC_RELEASE();
        }
        cb_push_back(cb_xn, py);
        cb_pop_front(cb_gamma, py);

        // the post-mix of the streams, with the coefficients this program was started with: nothing of this site
        // waits for it (the next site's terms, or the next program, read the streams)
        cb_reserve_back(cb_xout, px);
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            if constexpr (f_fp32) {
                unpack_pages(1);
            } else {
                copy_from(cb_f);
            }
            copy_tile(cb_f, b, 4);
            if constexpr (!f_fp32) {
                copy_from(cb_x);
            }
            unpack_pages(4);
            copy_streams(b);
            IHC_SFPU(ihc::post_saved<0>);
            IHC_SFPU(ihc::post_saved<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_xout);
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile<true>(k, cb_xout, 4 * b + k);
            }
            IHC_RELEASE();
        }
        cb_push_back(cb_xout, px);
        cb_pop_front(cb_f, py);
        cb_wait_front(cb_xout, px);
    }
#else
    // ---- post-mix (with the sum of squares of the new streams), or the sum of squares alone
    if constexpr (do_post) {
        cb_reserve_back(cb_xout, px);
        pack_reconfig_data_format(cb_xout);
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            if constexpr (!f_fp32) {
                copy_from(cb_f);
            }
            if constexpr (f_fp32) {
                unpack_pages(1);
            }
            copy_page_to<4, 3>(cb_f, b);
            if constexpr (!f_fp32) {
                copy_from(cb_x);
            }
            unpack_pages(4);
            copy_streams(b);
            IHC_SFPU(ihc::post_rows<0, do_pre>);
            IHC_SFPU(ihc::post_rows<1, do_pre>);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile<true>(k, cb_xout, 4 * b + k);
            }
            IHC_RELEASE();
        }
        cb_push_back(cb_xout, px);
        cb_pop_front(cb_f, py);
        // the streams are read again below: wait until the packer has written them back
        cb_wait_front(cb_xout, px);
    } else {
        unpack_pages(4);
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            copy_streams(b);
            IHC_SFPU(ihc::ss_rows<0>);
            IHC_SFPU(ihc::ss_rows<1>);
            tile_regs_commit();
            tile_regs_wait();
            IHC_RELEASE();
        }
    }

    if constexpr (do_pre && stop_after != 1 && sfpu_proj) {
        // ---- projection of this core's columns in the SFPU, then its partial sums to every core. One DEST section
        // for the whole pass: nothing is packed before its end.
        cb_wait_front(cb_w, w_tiles);
        copy_from(cb_x);
        sfpu_setup();
        tile_regs_acquire();
        for (uint32_t t = 0; t < px; ++t) {
            // the streams page into slot 4, its four fn pages into slots 0..3
            unpack_pages(1);
            copy_tile(cb_x, t, 4);
            if constexpr (block_unpack) {
                unpack_pages(4);
                UNPACK((ihc_unpack::run(cb_w, 4 * t)));
                MATH((llk_math_eltwise_unary_datacopy<
                      DataCopyType::A2D,
                      DST_ACCUM_MODE,
                      BroadcastType::NONE,
                      UnpackToDestEn>(0, cb_w)));
            } else {
                for (uint32_t j = 0; j < 4; ++j) {
                    copy_tile(cb_w, 4 * t + j, j);
                }
            }
#ifdef HY4_IHC_TERMS
            // (a program with a tail: the tail's text of the same sweeps, its cells; the same sums in the same order)
            proj_terms_sweeps();
        }
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2, 8, ihc::U_PART, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2 + 8, 8, ihc::U_PART + 2, -1>);
        IHC_SFPU(ihc::partial_cells_terms);
#else
            IHC_SFPU(ihc::proj_page<0>);
            IHC_SFPU(ihc::proj_page<1>);
            IHC_SFPU(ihc::proj_page<2>);
            IHC_SFPU(ihc::proj_page<3>);
        }
        IHC_SFPU(ihc::partial_cells_sfpu);
#endif
        tile_regs_commit();
        pack_page(5, cb_part);
        cb_pop_front(cb_w, w_tiles);
    }

    if constexpr (do_pre && stop_after != 1 && !sfpu_proj) {
        // ---- projection of this core's columns, then its partial sums to every core
        cb_wait_front(cb_xmm, mm_tiles);
        cb_wait_front(cb_w, mm_tiles);
        reconfig_full_operand<SrcOrder::Reverse>(cb_xmm, cb_w);
        matmul_init(cb_xmm, cb_w);
        tile_regs_acquire();
        if constexpr (mm32) {
            sfpu_setup();
            IHC_SFPU(ihc::zero_slot0);
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));  // the multiplies accumulate onto it
            for (uint32_t t = 0; t < mm_tiles; ++t) {
                matmul_tiles(cb_xmm, cb_w, t, t, 0);
            }
            sfpu_setup();
            IHC_SFPU(ihc::partial_cells_mm32);
        } else {
            for (uint32_t t = 0; t < mm_tiles; ++t) {
                matmul_tiles(cb_xmm, cb_w, t, t, 5);
            }
            sfpu_setup();
            IHC_SFPU(ihc::partial_cells);
        }
        tile_regs_commit();
        pack_page(5, cb_part);
        cb_pop_front(cb_xmm, mm_tiles);
        cb_pop_front(cb_w, mm_tiles);
    }

    if constexpr (do_pre && (stop_after == 0 || stop_after >= 3)) {
        // ---- the K partials -> coefficients (DEST slot 6, and the state tensor for the next post-mix)
        if (!root_exchange || is_root) {
            cb_wait_front(cb_xchg, xchg_pages);
            tile_regs_acquire();
            copy_from(cb_xchg);
#if defined(HY4_IHC_SPLIT) || defined(HY4_IHC_TERMS) || defined(HY4_IHC_NT)
            if constexpr (block_unpack && !low_unpack && xchg_pages <= 4) {
                // (the exchange pages in one unpacker run: consecutive fp32 pages into slots 0..xchg_pages - 1)
                unpack_pages(xchg_pages);
                copy_block(cb_xchg, 0);
            } else {
                for (uint32_t i = 0; i < xchg_pages; ++i) {
                    copy_tile(cb_xchg, i, i);
                }
            }
#else
            for (uint32_t i = 0; i < xchg_pages; ++i) {
                copy_tile(cb_xchg, i, i);
            }
#endif
            MATH((ckernel::sfpu::sqrt_init<false>()));
            IHC_SFPU(ihc::param_norm<K>);
            MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
            IHC_SFPU(ihc::param_sigmoid);
            IHC_SFPU(ihc::param_broadcast);
            if constexpr (root_exchange) {
                IHC_SFPU(ihc::zero_y2);
            }
            tile_regs_commit();
            pack_page(6, cb_coef_out);
            cb_pop_front(cb_xchg, xchg_pages);
        } else if constexpr (!defer_coef) {
            // the coefficient page the root core multicast into this core's state tensor
            cb_wait_front(cb_coef2, 1);
            tile_regs_acquire();
            copy_from(cb_coef2);
            copy_page_to<6, 0>(cb_coef2, 0);
            tile_regs_commit();
            tile_regs_wait();
            IHC_RELEASE();
            cb_pop_front(cb_coef2, 1);
        }
    }

    if constexpr (do_pre && (stop_after == 0 || stop_after >= 4)) {
        // ---- pre-mix: the collapsed sublayer input, and the sum of its squares
        cb_reserve_back(cb_y, py);
        pack_reconfig_data_format(cb_y);
        copy_from(cb_x);
        unpack_pages(4);
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            copy_streams(b);
            if constexpr (defer_coef) {
                if (b == 0 && !is_root) {
                    // (batch 0's streams are in before the root's coefficient page is waited for)
                    cb_wait_front(cb_coef2, 1);
                    copy_from(cb_coef2);
                    copy_tile(cb_coef2, 0, 6);
                    cb_pop_front(cb_coef2, 1);
                    copy_from(cb_x);
                    unpack_pages(4);
                }
            }
            IHC_SFPU(ihc::mix_rows<0>);
            IHC_SFPU(ihc::mix_rows<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(4, cb_y, b);
            IHC_RELEASE();
        }
        cb_push_back(cb_y, py);
    }

    if constexpr (do_pre && stop_after == 0) {
        // ---- this core's sum of y^2 to the root core; the root leaves 1 / RMS(y) per token row
        tile_regs_acquire();
        tile_regs_commit();
        pack_page(5, cb_part);
        if (is_root) {
            cb_wait_front(cb_xchg2, stat_pages);
            tile_regs_acquire();
            copy_from(cb_xchg2);
            for (uint32_t i = 0; i < stat_pages; ++i) {
                copy_tile(cb_xchg2, i, i);
            }
            MATH((ckernel::sfpu::sqrt_init<false>()));
            IHC_SFPU(ihc::stat_cells<K>);
            tile_regs_commit();
            pack_page(root_exchange ? 4 : 1, cb_stat);  // ihc::STAT_SLOT
            cb_pop_front(cb_xchg2, stat_pages);
        }
    }
    if constexpr (do_pre && debug) {
        tile_regs_acquire();
        tile_regs_commit();
        pack_page(5, cb_dbg);
    }
    if constexpr (do_pre && norm_out && stop_after == 0) {
        // ---- x = y * (1 / RMS(y) of the row) * gamma, fp32, packed as BF16: what the layer broadcasts
        cb_wait_front(cb_gamma, py);
        cb_wait_front(cb_y, py);
        cb_reserve_back(cb_xn, py);
        sfpu_setup();
        for (uint32_t b = 0; b < py; ++b) {
            tile_regs_acquire();
            copy_from(cb_y);
            copy_tile(cb_y, b, 4);
            copy_tile(cb_gamma, b, 0);
            if (b == 0) {
                // (y and gamma of the first page are in before the statistic is waited for)
                cb_wait_front(cb_stat_in, 1);
                copy_tile(cb_stat_in, 0, 5);  // stays in DEST for the other pages
            }
            IHC_SFPU(ihc::norm_rows<0>);
            IHC_SFPU(ihc::norm_rows<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_xn);
            pack_tile<true>(4, cb_xn, b);
            IHC_RELEASE();
        }
        cb_push_back(cb_xn, py);
        cb_pop_front(cb_stat_in, 1);
        cb_pop_front(cb_gamma, py);
    }
#ifdef HY4_IHC_RS_STAT
    if constexpr (do_pre && norm_out && stop_after == 0) {
        // ---- RS-stat (the DFly2 drafter's row scalar, spec 3.4): s = rsqrt(mean(x^2) + eps) of the norm's OUTPUT
        // rows, as the consumers of the hand-over read them: this core's BF16 pages of x back into DEST (exact), their
        // squares summed per lane, the sums to the root (the writer), and on the root the K sums -> s by the
        // statistic's own sweep (the constants page's 1 / C and the norm's eps). cb_xn is this kernel's own output: its
        // unpacker waits for what its packer pushed and never pops it (the writer does).
        cb_wait_front(cb_xn, py);
        tile_regs_acquire();
        IHC_SFPU(ihc::zero_y2);
        copy_from(cb_xn);
        for (uint32_t b = 0; b < py; ++b) {
            copy_tile(cb_xn, b, 4);
            IHC_SFPU(ihc::rs_rows<0>);
            IHC_SFPU(ihc::rs_rows<1>);
        }
        tile_regs_commit();
        pack_page(5, cb_part);
        if (is_root) {
            cb_wait_front(cb_xchg2, stat_pages);
            tile_regs_acquire();
            copy_from(cb_xchg2);
            for (uint32_t i = 0; i < stat_pages; ++i) {
                copy_tile(cb_xchg2, i, i);
            }
            MATH((ckernel::sfpu::sqrt_init<false>()));
            IHC_SFPU(ihc::stat_cells<K>);
            tile_regs_commit();
            // (ihc::STAT_SLOT: norm_out has the root exchange. The writer moves the page's face 0 into face 1 of every
            // statistic page)
            pack_page(4, cb_part);
            cb_pop_front(cb_xchg2, stat_pages);
        }
    }
#endif
#endif  // HY4_IHC_SPLIT
#ifdef HY4_IHC_TERMS
    // ---- the tail: the NEXT site's terms (ihc_sfpu.hpp). The one wait: a page of cb_tsig from this core's reader,
    // which pushes it in every outcome (its own prefetch is unconditional; its wait for another kernel's count is
    // bounded). The streams are final (the post-mix is packed and seen), the coefficient slot holds this site's
    // new post coefficients on every core. Nothing waits for the tail but the end of the program.
    {
        cb_wait_front(cb_tsig, 1);
        sfpu_setup();
        copy_from(cb_x);
        tile_regs_acquire();
        IHC_SFPU(ihc::zero_terms);
        unpack_pages(4);
        for (uint32_t b = 0; b < py; ++b) {
            copy_streams(b);
            IHC_SFPU(ihc::gram_rows<0, 0>);
            IHC_SFPU(ihc::gram_rows<0, 1>);
            IHC_SFPU(ihc::gram_rows<0, 2>);
            IHC_SFPU(ihc::gram_rows<0, 3>);
            IHC_SFPU(ihc::gram_rows<1, 0>);
            IHC_SFPU(ihc::gram_rows<1, 1>);
            IHC_SFPU(ihc::gram_rows<1, 2>);
            IHC_SFPU(ihc::gram_rows<1, 3>);
        }
        for (uint32_t t = 0; t < px; ++t) {
            // the streams page into slot 4, the next site's four fn pages of it into slots 0..3; G of the page
            // (2 pages) goes back over the first two of them
            unpack_pages(1);
            copy_tile(cb_x, t, 4);
            unpack_pages(4);
            copy_block(cb_tw, 4 * t);
            proj_terms_sweeps();
            IHC_SFPU(ihc::g_page<0>);
            IHC_SFPU(ihc::g_page<1>);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_tg);
            pack_tile<true>(4, cb_tg, 2 * t);
            pack_tile<true>(0, cb_tg, 2 * t + 1);
            IHC_RELEASE();
            tile_regs_acquire();
        }
        // the partials page behind G: A on its lanes, the Gram's rows, a zero cell for the products with F
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2, 8, ihc::U_PART, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_PACC2 + 8, 8, ihc::U_PART + 4, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_GRAM0, 8, ihc::U_PART + 1, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_GRAM0 + 8, 8, ihc::U_PART + 2, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_GRAM1, 8, ihc::U_PART + 5, -1>);
        IHC_SFPU(ihc::lanes_of<ihc::U_GRAM1 + 8, 8, ihc::U_PART + 6, -1>);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tg);
        pack_tile<true>(5, cb_tg, 2 * px);
        IHC_RELEASE();
        cb_pop_front(cb_tsig, 1);
    }
#endif
    cb_pop_front(cb_x, px);
    if constexpr (do_pre) {
        cb_pop_front(cb_const, 1);
    }
}

#endif
