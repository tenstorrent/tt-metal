// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate regime, FUSED single-RISC kernel (perf experiment single_risc_small_core).
//
// One RISC does the whole job of the page reader + page writer pair for its unit range:
//   issue the reads of block 0  ->  writer setup (common args, first-unit decomposition, accessor, jtab)
//   while they fly  ->  read barrier  ->  per block: issue the reads of block b+1 into the other slot set,
//   store block b to every out page of its units, flush, read barrier, post-process block b+1.
// No CB handoff (the CB is only an L1 region: no reserve/push/wait/pop), no second kernel. Several
// instances may run on one core (NCRISC + BRISC), each on its own unit range and its own slot region
// (region_offset bytes into the CB).
//
// The reader half (reads, coalesced runs, compact / widen / spread) and the writer half (odometers,
// jtab walk with raw NOC_CMD_BUF issue, count_writes) are the op's own code, moved here unchanged.
// RAW-LLK BYPASS: as in gen_repeat_page_writer.cpp (ncrisc_noc_fast_write without counter update,
// raw NOC_CMD_BUF stores, bank table); no kernel_lib helper streams TensorAccessor pages.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "gen_repeat_zones.hpp"

constexpr uint32_t MAX_DIMS = 8;
constexpr uint32_t MAX_JTAB = 64;

namespace {

template <uint32_t seg_bytes, uint32_t row_bytes>
inline uint32_t seg_len(uint32_t j) {
    const uint32_t left = row_bytes - j * seg_bytes;
    return left < seg_bytes ? left : seg_bytes;
}

inline void move_halves(uint32_t dst, uint32_t src, uint32_t bytes) {
    volatile uint16_t* d = reinterpret_cast<volatile uint16_t*>(dst);
    volatile uint16_t* s = reinterpret_cast<volatile uint16_t*>(src);
    const uint32_t halves = bytes / 2;
    if (dst < src) {
        for (uint32_t e = 0; e < halves; ++e) {
            d[e] = s[e];
        }
    } else {
        for (uint32_t e = halves; e > 0; --e) {
            d[e - 1] = s[e - 1];
        }
    }
}

template <bool DRAM>
struct BankPos {
    static constexpr uint32_t NB = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    uint32_t bank;
    uint32_t off;
    FORCE_INLINE static BankPos of(uint32_t page, uint32_t aligned_page) {
        const uint32_t row = page / NB;
        return {page - row * NB, row * aligned_page};
    }
};

FORCE_INLINE void count_writes(uint32_t n) {
    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(noc_index, n);
        inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(noc_index, n);
    } else {
        noc_nonposted_writes_num_issued[noc_index] += n;
        noc_nonposted_writes_acked[noc_index] += n;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t x_page_size = get_compile_time_arg_val(2);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t rep_w = get_compile_time_arg_val(5);
    constexpr uint32_t widen_by_noc = get_compile_time_arg_val(6);
    constexpr uint32_t x_row_pages = get_compile_time_arg_val(7);
    constexpr uint32_t x_seg_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t x_seg_stride = get_compile_time_arg_val(9);
    constexpr uint32_t out_row_pages = get_compile_time_arg_val(10);
    constexpr uint32_t out_seg_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t out_seg_stride = get_compile_time_arg_val(12);
    constexpr uint32_t out_page_size = get_compile_time_arg_val(13);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t num_dims = get_compile_time_arg_val(15);
    constexpr uint32_t write_reps = get_compile_time_arg_val(16);
    constexpr uint32_t depth = get_compile_time_arg_val(17);
    constexpr uint32_t region_offset = get_compile_time_arg_val(18);
    constexpr auto x_args = TensorAccessorArgs<19>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(num_dims >= 1 && num_dims <= MAX_DIMS, "num_dims out of range");
    constexpr uint32_t stick_bytes = out_page_bytes / write_reps;
    constexpr bool coalesce_layout = x_row_pages == 1 && slot_bytes == x_page_size && x_page_bytes == x_page_size;
    constexpr uint32_t out_row_bytes = x_page_bytes * rep_w;
    constexpr bool compact_x = x_row_pages > 1 && x_seg_stride != x_seg_bytes;
    constexpr bool spread_out = out_row_pages > 1 && out_seg_stride != out_seg_bytes;
    constexpr uint32_t set_bytes = block_pages * slot_bytes;

    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const uint32_t page_first = get_arg_val<uint32_t>(2);
    const uint32_t page_count = get_arg_val<uint32_t>(3);
    if (unit_count == 0) {
        return;
    }

    // ---- critical path first: the reads of block 0 ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page_size);
    using XAcc = std::remove_cv_t<decltype(x_accessor)>;
    constexpr bool coalesce = coalesce_layout && !XAcc::DSpec::is_interleaved;
    bool unit_runs = false;
    if constexpr (coalesce) {
        unit_runs = x_accessor.contiguous_page_stride() == 1;
    }
    const uint32_t region = get_write_ptr(cb_pages) + region_offset;

    auto issue_reads = [&](uint32_t slot, uint32_t page, uint32_t n) {
        if (coalesce && unit_runs) {
            const uint32_t end = page + n;
            while (page < end) {
                uint32_t run = 1;
                if constexpr (coalesce) {
                    run = x_accessor.num_contiguous_pages(page, end);
                }
                noc_async_read(x_accessor.get_noc_addr(page), slot, run * x_page_size);
                slot += run * x_page_size;
                page += run;
            }
        } else {
            for (uint32_t k = 0; k < n; ++k) {
                if constexpr (x_row_pages == 1) {
                    noc_async_read(x_accessor.get_noc_addr(page + k), slot, x_page_bytes);
                } else {
                    const uint32_t first = (page + k) * x_row_pages;
                    for (uint32_t j = 0; j < x_row_pages; ++j) {
                        noc_async_read(
                            x_accessor.get_noc_addr(first + j),
                            slot + j * x_seg_stride,
                            seg_len<x_seg_bytes, x_page_bytes>(j));
                    }
                }
                slot += slot_bytes;
            }
        }
    };

    // After the read barrier of a block: compact / widen / spread in place (the reader's post steps).
    auto post_block = [&](uint32_t base, uint32_t n) {
        if constexpr (compact_x) {
            invalidate_l1_cache();
            uint32_t slot = base;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t j = 1; j < x_row_pages; ++j) {
                    move_halves(slot + j * x_seg_bytes, slot + j * x_seg_stride, seg_len<x_seg_bytes, x_page_bytes>(j));
                }
                slot += slot_bytes;
            }
            invalidate_l1_cache();
        }
        if constexpr (rep_w > 1) {
            uint32_t slot = base;
            if constexpr (widen_by_noc) {
                for (uint32_t k = 0; k < n; ++k) {
                    const uint64_t src = get_noc_addr(slot);
                    for (uint32_t c = 1; c < rep_w; ++c) {
                        noc_async_read(src, slot + c * x_page_bytes, x_page_bytes);
                    }
                    slot += slot_bytes;
                }
                noc_async_read_barrier();
            } else {
                invalidate_l1_cache();
                for (uint32_t k = 0; k < n; ++k) {
                    if constexpr (x_page_bytes % 4 == 0) {
                        constexpr uint32_t words = x_page_bytes / 4;
                        uint32_t* p = reinterpret_cast<uint32_t*>(slot);
                        for (uint32_t c = 1; c < rep_w; ++c) {
                            for (uint32_t e = 0; e < words; ++e) {
                                p[c * words + e] = p[e];
                            }
                        }
                    } else {
                        constexpr uint32_t halves = x_page_bytes / 2;
                        uint16_t* p = reinterpret_cast<uint16_t*>(slot);
                        for (uint32_t c = 1; c < rep_w; ++c) {
                            for (uint32_t e = 0; e < halves; ++e) {
                                p[c * halves + e] = p[e];
                            }
                        }
                    }
                    slot += slot_bytes;
                }
                invalidate_l1_cache();
            }
        }
        if constexpr (spread_out) {
            invalidate_l1_cache();
            uint32_t slot = base;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t j = out_row_pages - 1; j > 0; --j) {
                    move_halves(
                        slot + j * out_seg_stride, slot + j * out_seg_bytes, seg_len<out_seg_bytes, out_row_bytes>(j));
                }
                slot += slot_bytes;
            }
            invalidate_l1_cache();
        }
    };

    const uint32_t n0 = page_count < block_pages ? page_count : block_pages;
    issue_reads(region, page_first, n0);

    // ---- writer setup, hidden behind block 0's read round trip ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t rep_total = get_common_arg_val<uint32_t>(2);
    uint32_t dim_in[num_dims], dim_rep[num_dims], stride_i[num_dims], stride_j[num_dims];
    for (uint32_t k = 0; k < num_dims; ++k) {
        dim_in[k] = get_common_arg_val<uint32_t>(3 + 4 * k);
        dim_rep[k] = get_common_arg_val<uint32_t>(4 + 4 * k);
        stride_i[k] = get_common_arg_val<uint32_t>(5 + 4 * k);
        stride_j[k] = get_common_arg_val<uint32_t>(6 + 4 * k);
    }
    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_size);
    uint32_t i_digit[num_dims], j_digit[num_dims];
#ifdef HOST_DECOMP
    // The host decomposed the first unit: RT args 4.. = base, jterm, j_cur, i_digit[], j_digit[] (no division).
    uint32_t base = get_arg_val<uint32_t>(4), jterm = get_arg_val<uint32_t>(5);
    uint32_t j_cur = get_arg_val<uint32_t>(6);
    for (uint32_t k = 0; k < num_dims; ++k) {
        i_digit[k] = get_arg_val<uint32_t>(7 + k);
        j_digit[k] = get_arg_val<uint32_t>(7 + num_dims + k);
    }
#else
    uint32_t i_lin = unit_first / rep_total;
    uint32_t j_lin = unit_first - i_lin * rep_total;
    uint32_t j_cur = j_lin;
    uint32_t base = 0, jterm = 0;
    for (int32_t k = num_dims - 1; k >= 0; --k) {
        const uint32_t iq = i_lin / dim_in[k];
        i_digit[k] = i_lin - iq * dim_in[k];
        i_lin = iq;
        base += i_digit[k] * stride_i[k];
        const uint32_t jq = j_lin / dim_rep[k];
        j_digit[k] = j_lin - jq * dim_rep[k];
        j_lin = jq;
        jterm += j_digit[k] * stride_j[k];
    }
#endif
    constexpr bool walk =
        !out_args.is_sharded && write_reps == 1 && out_row_pages == 1 && out_page_bytes <= NOC_MAX_BURST_SIZE;
    constexpr bool is_dram = out_args.is_dram;
    using Pos = BankPos<is_dram>;
    constexpr uint32_t NB = Pos::NB;
    const uint32_t aligned_page =
        align_power_of_2(out_page_size, interleaved_addr_gen::get_allocator_alignment<is_dram>());
    Pos jtab[walk ? MAX_JTAB : 1];
    const bool tab = walk && rep_total <= MAX_JTAB && unit_count >= 2 * rep_total;
    if constexpr (walk) {
        if (tab) {
            uint32_t jd[num_dims];
            uint32_t jt = 0;
            for (uint32_t k = 0; k < num_dims; ++k) {
                jd[k] = 0;
            }
            for (uint32_t j = 0; j < rep_total; ++j) {
                jtab[j] = Pos::of(jt, aligned_page);
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    jt += stride_j[k];
                    if (++jd[k] < dim_rep[k]) {
                        break;
                    }
                    jt -= dim_rep[k] * stride_j[k];
                    jd[k] = 0;
                }
            }
            ncrisc_noc_write_set_state<false /*posted*/, true /*one_packet*/>(
                noc_index, write_cmd_buf, out_accessor.get_noc_addr(0), out_page_bytes, NOC_UNICAST_WRITE_VC);
        }
    }
    uint32_t units_left = unit_count;
    uint32_t issued = 0;

    auto store_block = [&](uint32_t slot, uint32_t n) {
        for (uint32_t p = 0; p < n; ++p) {
            if (walk && tab) {
                const Pos bp = Pos::of(base, aligned_page);
                const uint32_t row_base = out_addr + bp.off;
                while (units_left > 0) {
                    uint32_t bank = bp.bank + jtab[j_cur].bank;
                    uint32_t dst = row_base + jtab[j_cur].off;
                    if (bank >= NB) {
                        bank -= NB;
                        dst += aligned_page;
                    }
                    const uint32_t xy = interleaved_addr_gen::get_noc_xy<is_dram>(bank, noc_index);
                    dst += interleaved_addr_gen::get_bank_offset<is_dram>(bank);
                    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy & NOC_COORDINATE_MASK);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, slot);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, dst);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                    ++issued;
                    --units_left;
                    if (++j_cur == rep_total) {
                        j_cur = 0;
                        break;
                    }
                }
            } else {
                while (units_left > 0) {
                    if constexpr (write_reps > 1) {
                        const uint32_t page = base + jterm;
                        for (uint32_t c = 0; c < write_reps; ++c) {
                            noc_async_write(slot, out_accessor.get_noc_addr(page, c * stick_bytes), stick_bytes);
                        }
                    } else if constexpr (out_row_pages == 1 && out_page_bytes <= NOC_MAX_BURST_SIZE) {
                        const uint64_t dst = out_accessor.get_noc_addr(base + jterm);
                        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                        ncrisc_noc_fast_write<noc_mode, false, false /*update_counter*/>(
                            noc_index,
                            write_cmd_buf,
                            slot,
                            dst,
                            out_page_bytes,
                            NOC_UNICAST_WRITE_VC,
                            false,
                            false,
                            1,
                            true,
                            false);
                        ++issued;
                    } else if constexpr (out_row_pages == 1) {
                        noc_async_write(slot, out_accessor.get_noc_addr(base + jterm), out_page_bytes);
                    } else {
                        const uint32_t first = (base + jterm) * out_row_pages;
                        for (uint32_t s = 0; s < out_row_pages; ++s) {
                            const uint32_t left = out_page_bytes - s * out_seg_bytes;
                            noc_async_write(
                                slot + s * out_seg_stride,
                                out_accessor.get_noc_addr(first + s),
                                left < out_seg_bytes ? left : out_seg_bytes);
                        }
                    }
                    --units_left;
                    int32_t k = num_dims - 1;
                    for (; k >= 0; --k) {
                        jterm += stride_j[k];
                        if (++j_digit[k] < dim_rep[k]) {
                            break;
                        }
                        jterm -= dim_rep[k] * stride_j[k];
                        j_digit[k] = 0;
                    }
                    if (k < 0) {
                        break;
                    }
                }
            }
            for (int32_t k = num_dims - 1; k >= 0; --k) {
                base += stride_i[k];
                if (++i_digit[k] < dim_in[k]) {
                    break;
                }
                base -= dim_in[k] * stride_i[k];
                i_digit[k] = 0;
            }
            slot += slot_bytes;
        }
        count_writes(issued);
        issued = 0;
    };

    noc_async_read_barrier();
    post_block(region, n0);

    uint32_t set = 0;
    for (uint32_t done = 0; done < page_count; done += block_pages) {
        const uint32_t left = page_count - done;
        const uint32_t n = left < block_pages ? left : block_pages;
        const uint32_t cur = region + set * set_bytes;
        const uint32_t next_done = done + block_pages;
        const bool has_next = next_done < page_count;
        const uint32_t nn =
            has_next ? ((page_count - next_done) < block_pages ? (page_count - next_done) : block_pages) : 0;
        const uint32_t next_set = (depth > 1) ? (set + 1 == depth ? 0 : set + 1) : 0;
        const uint32_t nxt = region + next_set * set_bytes;
        if constexpr (depth > 1) {
            // The other slot set's writes were flushed at the end of the previous block.
            if (has_next) {
                issue_reads(nxt, page_first + next_done, nn);
            }
            store_block(cur, n);
            noc_async_writes_flushed();
            if (has_next) {
                noc_async_read_barrier();
                post_block(nxt, nn);
            }
        } else {
            store_block(cur, n);
            noc_async_writes_flushed();
            if (has_next) {
                issue_reads(nxt, page_first + next_done, nn);
                noc_async_read_barrier();
                post_block(nxt, nn);
            }
        }
        set = next_set;
    }
    noc_async_write_barrier();
}
