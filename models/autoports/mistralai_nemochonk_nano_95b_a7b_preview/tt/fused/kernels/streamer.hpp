// SPDX-License-Identifier: Apache-2.0
// STREAMER stage: a table-driven matvec worker.  out[B, n_slice] = act[B, K] @ W[K, n_slice] for each job of the
// table, weights streamed from this core's DRAM region into an L1 ring as far ahead as the ring allows (across job
// boundaries), bf16 activations x bfp8/bf16 weights with fp32 accumulation (custom_mm, LoFi), output slice NoC-written
// to the consumer(s) with a semaphore increment.  README.md has the table formats.
//
//   NCRISC  streamer_reader   weight blocks DRAM -> ring CB (w_cb), static or indexed (expert) segments
//   BRISC   streamer_writer   per job: wait the activation semaphore, hand the activation CB to compute; send the
//                             output groups to the destinations, signal them
//   TRISC   streamer_compute  per job: matmul blocks from the ring, optional epilogue, pack to the job's out CB
#pragma once

#include "fused_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/experimental/custom_mm.h"
#include "custom_mm_hifi2.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/experimental/pack_block.h"
#ifdef TRISC_MATH
#include "sfpu_clamped_sq_relu.h"
#endif
#endif

namespace ncf::streamer {

// ---------------------------------------------------------------- job table (common runtime args, all RISCs)
//   [0] num_jobs, then JOB_WORDS per job:
constexpr uint32_t JOB_WORDS = 12;
enum : uint32_t {
    J_KT = 0,       // K tiles
    J_NT = 1,       // N tiles on this core (every streamer core of the role has the same count)
    J_CT = 2,       // output tiles per weight block (ct * kb == block_tiles)
    J_KB = 3,       // K tiles per weight block
    J_ACT_CB = 4,   // activation CB ([R,32] tiles, RT row tiles x KT)
    J_ACT_SEM = 5,  // semaphore (id or L1 address, resolve_sem) to wait on before using the activation;
                    // NO_SEM = same activation as the previous job (already handed over)
    J_ACT_COUNT = 6,  // semaphore value meaning "activation complete"
    J_OUT_CB = 7,     // output CB ([R,32] tiles; data format = output dtype)
    J_EPI = 8,        // epilogue bits: 1 clamped squared ReLU relu(16 tanh(x/16))^2, 2 round for LoFi (sfpu_round.h)
    J_FLAGS = 9,      // bit0: last job using this activation (compute pops it)
    J_STAGE = 10,     // k1 | count1 << 16: K tiles [0, k1) of every row tile valid at act_sem >= count1 (0: none)
    J_KRANGE = 11,    // k_off | act_kt << 16: this job reads act tiles [k_off, k_off + kt) of rows of act_kt tiles
                      // (a K slice of a wider activation; 0: k_off 0, act_kt = kt)
};
constexpr uint32_t EPI_NONE = 0;
constexpr uint32_t EPI_CLAMPED_SQ_RELU = 1;  // bit 0
constexpr uint32_t EPI_ROUND = 2;            // bit 1: round to the 1+6 mantissa bits LoFi multiplies (sfpu_round.h)
constexpr uint32_t EPI_RNE16 = 4;            // bit 2: round to nearest bf16 (bf16 outputs that feed no matvec)
constexpr uint32_t FLAG_POP_ACT = 1;
constexpr uint32_t FLAG_HIFI2 = 2;  // two fidelity phases (custom_mm_hifi2.h): weights with more than 1+4 mantissa bits
constexpr uint32_t FLAG_HIFI2_PAIR = 4;  // experiment: the phase-pair variant instead of the phase-major one
constexpr uint32_t FLAG_KMAJOR = 8;  // K-block-major over chunks of 4 / (RT ct) output groups held in DEST
constexpr uint32_t DEST_TILES = 4;   // fp32 custom_mm tiles in one DEST half

struct Job {
    uint32_t kt, nt, ct, kb, act_cb, act_sem, act_count, out_cb, epi, flags, stage, krange;
    // activation tiles of this job's activation CB (RT rows of act_kt tiles; act_kt >= kt with a K slice)
    FORCE_INLINE uint32_t act_kt() const { return (krange >> 16) ? (krange >> 16) : kt; }
    FORCE_INLINE uint32_t k_off() const { return krange & 0xFFFF; }
    FORCE_INLINE void load(ArgCursor& c) {
        kt = c.next();
        nt = c.next();
        ct = c.next();
        kb = c.next();
        act_cb = c.next();
        act_sem = c.next();
        act_count = c.next();
        out_cb = c.next();
        epi = c.next();
        flags = c.next();
        stage = c.next();
        krange = c.next();
    }
};

// ---------------------------------------------------------------- NCRISC: weight streaming
// Per-core runtime args at the cursor: num_segments, then SEG_WORDS per segment:
//   0 DRAM address (offset in the bank), 1 bank id, 2 blocks, 3 index-ready semaphore (resolve_sem; NO_SEM =
//   static segment), 4 index L1 address (uint32 expert id), 5 bytes per index step (address += id * step)
// then the cross-program prefetch: pre (blocks the previous program already put at the start of this ring: pushed
// without reading; the segments above start after them), num_prefetch, then PF_WORDS per prefetch segment (blocks
// of the NEXT program's stream read into its ring, read after this program's own blocks):
//   0 DRAM address, 1 bank id, 2 blocks, 3 block bytes, 4 L1 destination (the next ring's base + offset)
constexpr uint32_t SEG_WORDS = 6;
constexpr uint32_t PF_WORDS = 5;
constexpr uint32_t MAX_DESTS = 16;  // destinations per job and core

#if defined(COMPILE_FOR_NCRISC)
template <uint32_t w_cb, uint32_t block_tiles, uint32_t max_inflight, uint32_t vc>
FORCE_INLINE void reader(ArgCursor pc, Tracer& tr) {
    static_assert(max_inflight >= 1 && max_inflight <= 8, "1..8 blocks in flight");
    const uint32_t tile_bytes = get_tile_size(w_cb);
    const uint32_t block_bytes = block_tiles * tile_bytes;
    auto& iface = get_local_cb_interface(w_cb);
    const uint32_t ring_base = iface.fifo_limit - iface.fifo_size;
    const uint32_t ring_end = iface.fifo_limit;

    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t inflight = 0;
    uint32_t trid_issue = 1, trid_done = 1;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(trid_done);
        cb_push_back(w_cb, block_tiles);
        trid_done = trid_done == max_inflight ? 1 : trid_done + 1;
        --inflight;
    };

    const uint32_t nseg = pc.next();
    tr.mark(0x100);
    ArgCursor pf = pc;  // the prefetch section follows the segments
    pf.i += nseg * SEG_WORDS;
    const uint32_t pre = pf.next();
    if (pre) {
        cb_reserve_back(w_cb, pre * block_tiles);
        cb_push_back(w_cb, pre * block_tiles);
    }
    for (uint32_t s = 0; s < nseg; ++s) {
        uint32_t addr = pc.next();
        const uint32_t bank = pc.next();
        const uint32_t blocks = pc.next();
        const uint32_t idx_sem = pc.next();
        const uint32_t idx_addr = pc.next();
        const uint32_t idx_step = pc.next();
        if (idx_sem != NO_SEM) {
            noc_semaphore_wait_min(sem_ptr(resolve_sem(idx_sem)), 1);
            addr += *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(resolve_addr(idx_addr)) * idx_step;
        }
        const uint64_t base = get_noc_addr_from_bank_id<true>(bank, 0);
        noc_async_read_one_packet_set_state<true>(base, block_bytes, vc);
        for (uint32_t b = 0; b < blocks; ++b) {
            if (inflight == max_inflight) {
                retire();
            }
            cb_reserve_back(w_cb, (inflight + 1) * block_tiles);
            uint32_t dst = get_write_ptr(w_cb) + inflight * block_bytes;
            if (dst >= ring_end) {
                dst -= ring_end - ring_base;
            }
            noc_async_read_set_trid(trid_issue);
            noc_async_read_one_packet_with_state_with_trid((uint32_t)base, addr, dst, trid_issue);
            addr += block_bytes;
            trid_issue = trid_issue == max_inflight ? 1 : trid_issue + 1;
            ++inflight;
        }
    }
    while (inflight) {
        retire();
    }
    tr.mark(0x1FF);
    const uint32_t npf = pf.next();
    for (uint32_t s = 0; s < npf; ++s) {
        uint32_t addr = pf.next();
        const uint32_t bank = pf.next();
        const uint32_t blocks = pf.next();
        const uint32_t bbytes = pf.next();
        uint32_t dst = pf.next();
        const uint64_t base = get_noc_addr_from_bank_id<true>(bank, 0);
        noc_async_read_one_packet_set_state<true>(base, bbytes, vc);
        for (uint32_t b = 0; b < blocks; ++b) {
            noc_async_read_one_packet_with_state<true>(addr, dst);
            addr += bbytes;
            dst += bbytes;
        }
    }
    if (npf) {
        noc_async_read_barrier();
        tr.mark(0x1FE);
    }
}
#endif

// ---------------------------------------------------------------- BRISC: activation hand-off and output sends
// Per-core runtime args: the job table, then per job num_dests (<= MAX_DESTS) and DEST_WORDS per destination.
// Destinations cover tile ranges of this core's nt output tiles aligned to the job's ct groups.
#if defined(COMPILE_FOR_BRISC)
template <uint32_t RT>
FORCE_INLINE void writer(ArgCursor jobs, ArgCursor pc, Tracer& tr) {
    const uint32_t njobs = jobs.next();
    for (uint32_t j = 0; j < njobs; ++j) {
        Job job;
        job.load(jobs);
        if (job.act_sem != NO_SEM) {
            // landing CB filled by remote producers: wait for all of them, then hand it to compute
            const uint32_t na = RT * job.act_kt();
            cb_reserve_back(job.act_cb, na);
            if (job.stage) {  // two-step hand-off: 1 tile at count1 (K tiles [0, k1) valid), the rest at act_count
                noc_semaphore_wait_min(sem_ptr(resolve_sem(job.act_sem)), job.stage >> 16);
                cb_push_back(job.act_cb, 1);
                tr.mark(0x240 + j);
                noc_semaphore_wait_min(sem_ptr(resolve_sem(job.act_sem)), job.act_count);
                cb_push_back(job.act_cb, na - 1);
            } else {
                noc_semaphore_wait_min(sem_ptr(resolve_sem(job.act_sem)), job.act_count);
                cb_push_back(job.act_cb, na);
            }
            tr.mark(0x200 + j);
        }
        const uint32_t ndest = pc.next();
        Dest dests[MAX_DESTS];
        for (uint32_t d = 0; d < ndest; ++d) {
            dests[d].load(pc);
        }
        const uint32_t out_tile_bytes = get_tile_size(job.out_cb);
        const uint32_t groups = job.nt / job.ct;
        const uint32_t group_tiles = RT * job.ct;
        for (uint32_t g = 0; g < groups; ++g) {
            cb_wait_front(job.out_cb, group_tiles);
            const uint32_t src = get_read_ptr(job.out_cb);
            const uint32_t t0 = g * job.ct;
            for (uint32_t d = 0; d < ndest; ++d) {
                const Dest& e = dests[d];
                if (t0 < e.first || t0 >= e.first + e.count) {
                    continue;
                }
                if (e.kind == KIND_DRAM_TILES) {
                    // [R,32] output tile = face0 (R x 16) then face1 (R x 16): two runs into the 32x32 tile
                    const uint32_t run = out_tile_bytes / 2;  // R * 16 elements; face1 of a 32x32 tile at page / 4
                    for (uint32_t c = 0; c < job.ct; ++c) {
                        const uint32_t n = e.x0 + (t0 - e.first) + c;
                        const uint32_t a = e.addr + (n / e.y0) * e.x1;
                        for (uint32_t rt = 0; rt < RT; ++rt) {
                            if (!e.takes_rt(rt)) {
                                continue;
                            }
                            const uint32_t s0 = src + (rt * job.ct + c) * out_tile_bytes;
                            const uint32_t roff = rt * run;  // rows rt*R.. of the 32x32 tile (16 elements per row)
                            noc_async_write(s0, get_noc_addr_from_bank_id<true>(n % e.y0, a + roff), run);
                            noc_async_write(s0 + run, get_noc_addr_from_bank_id<true>(n % e.y0, a + e.x1 / 4 + roff),
                                            run);
                        }
                    }
                    continue;
                }
                const uint32_t off = (t0 - e.first) * out_tile_bytes;
                for (uint32_t rt = 0; rt < RT; ++rt) {
                    if (e.takes_rt(rt)) {
                        e.write(src + rt * job.ct * out_tile_bytes, off + rt * e.row_stride, job.ct * out_tile_bytes);
                    }
                }
                if (t0 + job.ct == e.first + e.count) {
                    e.signal();
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(job.out_cb, group_tiles);
        }
        tr.mark(0x280 + j);
    }
    noc_async_write_barrier();
}
#endif

// ---------------------------------------------------------------- TRISC: matmul + epilogue + pack
#if defined(COMPILE_FOR_TRISC)
constexpr auto MM_LAYOUT = CustomMmDestLayout::DefaultSplitAcc;

template <uint32_t w_cb, uint32_t block_tiles, uint32_t RT, bool transpose_w>
FORCE_INLINE void compute(ArgCursor jobs, Tracer& tr) {
    const uint32_t njobs = jobs.next();
    bool first = true;
    uint32_t last_out_cb = 0;
    for (uint32_t j = 0; j < njobs; ++j) {
        Job job;
        job.load(jobs);
        last_out_cb = job.out_cb;
        if (first) {
            custom_mm_block_init<transpose_w, MM_LAYOUT>(job.act_cb, w_cb, job.out_cb, job.ct);
            first = false;
        } else {
            reconfig_full_operand<SrcOrder::Reverse>(job.act_cb, w_cb);
            pack_reconfig_data_format(job.out_cb);
            custom_mm_block_init_short<transpose_w, MM_LAYOUT>(job.act_cb, w_cb, job.out_cb, job.ct);
        }
        const bool hifi = job.flags & (FLAG_HIFI2 | FLAG_HIFI2_PAIR);
        const bool pair = job.flags & FLAG_HIFI2_PAIR;
        if (pair) {
            MATH((ncf_mm::hifi2_init<transpose_w>(job.act_cb, job.ct)));
        } else if (hifi) {
            MATH((ncf_mm::pm_init<transpose_w>(job.ct)));
        }
        if (job.epi & EPI_CLAMPED_SQ_RELU) {
            MATH((ncf_sfpu::clamped_sq_relu_init()));
        } else if (job.epi & (EPI_ROUND | EPI_RNE16)) {
            MATH((ncf_sfpu::round_srcb_init()));
        }
        if (pair && job.epi != EPI_NONE) {
            MATH((ncf_mm::hifi2_reinit<transpose_w>()));  // the SFPU init reset ADDR_MOD_7
        } else if (hifi && job.epi != EPI_NONE) {
            MATH((ncf_mm::pm_reinit<transpose_w>()));
        }
        pack_block_contiguous_init(job.out_cb);
        const uint32_t k1 = job.stage & 0xFFFF;
        const uint32_t akt = job.act_kt(), koff = job.k_off();
        if (job.act_sem != 0xFFFFFFFF) {
            cb_wait_front(job.act_cb, k1 ? 1 : RT * akt);
        }
        tr.mark(0x300 + j);
        const uint32_t groups = job.nt / job.ct;
        const uint32_t kblocks = job.kt / job.kb;
        const uint32_t group_tiles = RT * job.ct;
        if (job.flags & FLAG_KMAJOR) {
            // chunks of cg groups accumulate together in DEST (group gi of the chunk at DEST tiles gi * group_tiles);
            // K blocks outer so the blocks below k1 run before the activation is complete (stage)
            const uint32_t cg = DEST_TILES / group_tiles ? DEST_TILES / group_tiles : 1;
            bool full = k1 == 0;
            for (uint32_t c0 = 0; c0 < groups; c0 += cg) {
                const uint32_t ng = groups - c0 < cg ? groups - c0 : cg;
                tile_regs_acquire();
                if (hifi) {
                    MATH((ncf_mm::reset_fidelity()));
                }
                for (uint32_t kb = 0; kb < kblocks; ++kb) {
                    const uint32_t k0 = kb * job.kb;
                    if (!full && k0 >= k1) {
                        cb_wait_front(job.act_cb, RT * akt);
                        tr.mark(0x340 + j);
                        full = true;
                    }
                    const bool last = kb + 1 == kblocks;
                    for (uint32_t gi = 0; gi < ng; ++gi) {
                        cb_wait_front(w_cb, block_tiles);
                        for (uint32_t rt = 0; rt < RT; ++rt) {
                            const uint32_t d = gi * group_tiles + rt * job.ct;
                            UNPACK((llk_unpack_AB_custom_mm<false>(job.act_cb, w_cb, rt * akt + koff + k0, 0, job.kb,
                                                                   job.ct)));
                            if (hifi) {
                                MATH((ncf_mm::pm_block(d, job.kb)));
                            } else if (last) {
                                MATH((llk_math_custom_mm<MM_LAYOUT, true>(job.act_cb, w_cb, d, job.kb, job.ct)));
                            } else {
                                MATH((llk_math_custom_mm<MM_LAYOUT, false>(job.act_cb, w_cb, d, job.kb, job.ct)));
                            }
                        }
                        cb_pop_front(w_cb, block_tiles);
                    }
                }
                const uint32_t n = ng * group_tiles;
                if (job.epi == (EPI_CLAMPED_SQ_RELU | EPI_ROUND)) {
                    for (uint32_t t = 0; t < n; ++t) {
                        MATH((ncf_sfpu::clamped_sq_relu_tile<true>(t)));
                    }
                } else if (job.epi == EPI_CLAMPED_SQ_RELU) {
                    for (uint32_t t = 0; t < n; ++t) {
                        MATH((ncf_sfpu::clamped_sq_relu_tile<false>(t)));
                    }
                } else if (job.epi == EPI_ROUND) {
                    for (uint32_t t = 0; t < n; ++t) {
                        MATH((ncf_sfpu::round_srcb_tile(t)));
                    }
                } else if (job.epi == EPI_RNE16) {
                    for (uint32_t t = 0; t < n; ++t) {
                        MATH((ncf_sfpu::round_bf16_tile(t)));
                    }
                }
                tile_regs_commit();
                cb_reserve_back(job.out_cb, n);
                tile_regs_wait();
                pack_block_contiguous(0, job.out_cb, n);
                cb_push_back(job.out_cb, n);
                tile_regs_release();
            }
            if (!full) {
                cb_wait_front(job.act_cb, RT * akt);  // k1 past every block: still take the whole activation
            }
            if (job.flags & FLAG_POP_ACT) {
                cb_pop_front(job.act_cb, RT * akt);
            }
            tr.mark(0x380 + j);
            continue;
        }
        for (uint32_t g = 0; g < groups; ++g) {
            tile_regs_acquire();
            if (hifi) {
                MATH((ncf_mm::reset_fidelity()));  // SFPU instructions of the last epilogue may have advanced it
            }
            for (uint32_t kb = 0; kb < kblocks; ++kb) {
                cb_wait_front(w_cb, block_tiles);
                const uint32_t k0 = kb * job.kb;
                const bool last = kb + 1 == kblocks;
                for (uint32_t rt = 0; rt < RT; ++rt) {
                    UNPACK((llk_unpack_AB_custom_mm<false>(job.act_cb, w_cb, rt * akt + koff + k0, 0, job.kb, job.ct)));
                    if (hifi && !pair) {
                        MATH((ncf_mm::pm_block(rt * job.ct, job.kb)));
                    } else if (pair) {
                        if (last) {
                            MATH((ncf_mm::hifi2_block<true>(job.act_cb, rt * job.ct, job.kb, job.ct)));
                        } else {
                            MATH((ncf_mm::hifi2_block<false>(job.act_cb, rt * job.ct, job.kb, job.ct)));
                        }
                    } else if (last) {
                        MATH((llk_math_custom_mm<MM_LAYOUT, true>(job.act_cb, w_cb, rt * job.ct, job.kb, job.ct)));
                    } else {
                        MATH((llk_math_custom_mm<MM_LAYOUT, false>(job.act_cb, w_cb, rt * job.ct, job.kb, job.ct)));
                    }
                }
                cb_pop_front(w_cb, block_tiles);
            }
            if (job.epi == (EPI_CLAMPED_SQ_RELU | EPI_ROUND)) {
                for (uint32_t t = 0; t < group_tiles; ++t) {
                    MATH((ncf_sfpu::clamped_sq_relu_tile<true>(t)));
                }
            } else if (job.epi == EPI_CLAMPED_SQ_RELU) {
                for (uint32_t t = 0; t < group_tiles; ++t) {
                    MATH((ncf_sfpu::clamped_sq_relu_tile<false>(t)));
                }
            } else if (job.epi == EPI_ROUND) {
                for (uint32_t t = 0; t < group_tiles; ++t) {
                    MATH((ncf_sfpu::round_srcb_tile(t)));
                }
            } else if (job.epi == EPI_RNE16) {
                for (uint32_t t = 0; t < group_tiles; ++t) {
                    MATH((ncf_sfpu::round_bf16_tile(t)));
                }
            }
            tile_regs_commit();
            cb_reserve_back(job.out_cb, group_tiles);
            tile_regs_wait();
            pack_block_contiguous(0, job.out_cb, group_tiles);
            cb_push_back(job.out_cb, group_tiles);
            tile_regs_release();
        }
        if (job.flags & FLAG_POP_ACT) {
            cb_pop_front(job.act_cb, RT * akt);
        }
        tr.mark(0x380 + j);
    }
    custom_mm_block_uninit<MM_LAYOUT>(last_out_cb);
}
#endif

}  // namespace ncf::streamer
