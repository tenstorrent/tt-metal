// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate, shard-stationary split, DIRECT variant (perf experiment).
//
// x is height-sharded in L1 and every shard core owns the (x page, repetition) units of its own pages. The
// x pages are already in this core's L1 at  shard base + local page index * x_page_size, so no reader copy
// and no CB: the same kernel runs on NCRISC and BRISC (each on its own NoC), each storing one contiguous half
// of the core's units straight from the shard into the interleaved out.
//
// Unit u = i * R_tot + j (i-major, as the op's page writer): out page = base(i) + jterm(j), walked by the
// same odometers. MODE selects how the destination is computed and how the write is issued:
//   0  TensorAccessor::get_noc_addr(page) + noc_async_write          (the op's writer, minus the CB)
//   1  incremental (bank, bank row) walk + bank table + noc_async_write
//   2  incremental walk + raw command-buffer issue: the command-buffer state (ctrl, len, ret-addr-mid)
//      is set ONCE (noc_async_write_one_packet_set_state); per write only src lo, dst lo, dst coordinate
//      and the send request are written; the write counters are bumped once at the end.
//
// The walk: every odometer step changes the out page by a delta that only depends on the odometer level the
// carry stops at; each delta is split once (floor divmod by the out bank count) into a bank step and a bank
// row step, so a step is two adds and one compare (no per-page division by a non-power-of-2 bank count).
//
// Raw-API justification (MODE 1/2): bypasses TensorAccessor::get_noc_addr (per-page divide by NUM_L1_BANKS +
// table lookups) and noc_async_write (re-writes all 7 command-buffer registers per page). Interleaved out only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t MAX_DIMS = 8;

struct Step {
    uint32_t row_bytes;  // bank row step * out_page_size (two's complement for a negative step)
    uint32_t bank;       // bank step in [0, num_banks)
};

template <uint32_t num_banks, uint32_t out_page_size>
inline Step make_step(int32_t delta) {
    int32_t q = delta / static_cast<int32_t>(num_banks);
    int32_t r = delta - q * static_cast<int32_t>(num_banks);
    if (r < 0) {
        r += num_banks;
        q -= 1;
    }
    return Step{static_cast<uint32_t>(q) * out_page_size, static_cast<uint32_t>(r)};
}

template <uint32_t num_banks, uint32_t out_page_size>
FORCE_INLINE void advance(uint32_t& bank, uint32_t& row, const Step& s) {
    bank += s.bank;
    row += s.row_bytes;
    if (bank >= num_banks) {
        bank -= num_banks;
        row += out_page_size;
    }
}

void kernel_main() {
    constexpr uint32_t x_page_size = get_compile_time_arg_val(0);    // shard page pitch in L1
    constexpr uint32_t out_page_size = get_compile_time_arg_val(1);  // aligned out page (bank row pitch)
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(2);    // bytes of one write
    constexpr uint32_t write_reps = get_compile_time_arg_val(3);     // writes per out page (ROW_MAJOR rep_w)
    constexpr uint32_t num_dims = get_compile_time_arg_val(4);
    constexpr uint32_t mode = get_compile_time_arg_val(5);
    constexpr bool out_dram = get_compile_time_arg_val(6) != 0;
    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr uint32_t num_banks = out_dram ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    static_assert(num_dims >= 1 && num_dims <= MAX_DIMS, "num_dims out of range");
    static_assert(mode != 2 || stick_bytes <= NOC_MAX_BURST_SIZE, "lean issue needs one packet per write");

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rep_total = get_common_arg_val<uint32_t>(1);
    uint32_t dim_in[num_dims], dim_rep[num_dims], stride_i[num_dims], stride_j[num_dims];
    for (uint32_t k = 0; k < num_dims; ++k) {
        dim_in[k] = get_common_arg_val<uint32_t>(2 + 4 * k);
        dim_rep[k] = get_common_arg_val<uint32_t>(3 + 4 * k);
        stride_i[k] = get_common_arg_val<uint32_t>(4 + 4 * k);
        stride_j[k] = get_common_arg_val<uint32_t>(5 + 4 * k);
    }

    const uint32_t unit_first = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    uint32_t src = get_arg_val<uint32_t>(2);  // L1 address of the first unit's x page in this core's shard
    if (unit_count == 0) {
        return;
    }

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_size);

    uint32_t i_digit[num_dims], j_digit[num_dims];
    uint32_t i_lin = unit_first / rep_total;
    uint32_t j_lin = unit_first - i_lin * rep_total;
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

    if constexpr (mode == 0) {
        DeviceZoneScopedN("store_all");
        for (uint32_t u = 0; u < unit_count; ++u) {
            const uint32_t page = base + jterm;
            if constexpr (write_reps == 1) {
                noc_async_write(src, out_accessor.get_noc_addr(page), stick_bytes);
            } else {
                for (uint32_t c = 0; c < write_reps; ++c) {
                    noc_async_write(src, out_accessor.get_noc_addr(page, c * stick_bytes), stick_bytes);
                }
            }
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
                for (int32_t m = num_dims - 1; m >= 0; --m) {
                    base += stride_i[m];
                    if (++i_digit[m] < dim_in[m]) {
                        break;
                    }
                    base -= dim_in[m] * stride_i[m];
                    i_digit[m] = 0;
                }
                src += x_page_size;
            }
        }
    } else {
        // Page deltas per carry level, split into (bank row, bank) steps.
        Step step_i[num_dims], step_j[num_dims];
        int32_t tail_i = 0, tail_j = 0;  // sum over m > k of (D_m - 1) * S_m
        for (int32_t k = num_dims - 1; k >= 0; --k) {
            step_i[k] = make_step<num_banks, out_page_size>(static_cast<int32_t>(stride_i[k]) - tail_i);
            step_j[k] = make_step<num_banks, out_page_size>(static_cast<int32_t>(stride_j[k]) - tail_j);
            tail_i += static_cast<int32_t>((dim_in[k] - 1) * stride_i[k]);
            tail_j += static_cast<int32_t>((dim_rep[k] - 1) * stride_j[k]);
        }
        const Step wrap_j = make_step<num_banks, out_page_size>(-tail_j);

        const uint32_t page0 = base + jterm;
        const uint32_t row0 = page0 / num_banks;
        uint32_t bank = page0 - row0 * num_banks;
        uint32_t row = out_addr + row0 * out_page_size;  // bank-local address minus the bank's offset

        if constexpr (mode == 2) {
            noc_async_write_one_packet_set_state(
                noc_address_backend::bank_address<out_dram>(
                    bank, row + interleaved_addr_gen::get_bank_offset<out_dram>(bank), noc_index),
                stick_bytes);
        }

        DeviceZoneScopedN("store_all");
        for (uint32_t u = 0; u < unit_count; ++u) {
            const uint32_t dst = row + interleaved_addr_gen::get_bank_offset<out_dram>(bank);
            if constexpr (mode == 1) {
                const uint64_t noc_dst = noc_address_backend::bank_address<out_dram>(bank, dst, noc_index);
                for (uint32_t c = 0; c < write_reps; ++c) {
                    noc_async_write(src, noc_dst + c * stick_bytes, stick_bytes);
                }
            } else {
                const uint32_t coord = interleaved_addr_gen::get_noc_xy<out_dram>(bank, noc_index);
                for (uint32_t c = 0; c < write_reps; ++c) {
                    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, src);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, dst + c * stick_bytes);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, coord);
                    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                }
            }
            int32_t k = num_dims - 1;
            for (; k >= 0; --k) {
                if (++j_digit[k] < dim_rep[k]) {
                    break;
                }
                j_digit[k] = 0;
            }
            if (k >= 0) {
                advance<num_banks, out_page_size>(bank, row, step_j[k]);
            } else {
                advance<num_banks, out_page_size>(bank, row, wrap_j);
                int32_t m = num_dims - 1;
                for (; m >= 0; --m) {
                    if (++i_digit[m] < dim_in[m]) {
                        break;
                    }
                    i_digit[m] = 0;
                }
                if (m >= 0) {
                    advance<num_banks, out_page_size>(bank, row, step_i[m]);
                }
                src += x_page_size;
            }
        }
        if constexpr (mode == 2) {
            // Before the barrier: the counters only feed the flush / barrier checks.
            if constexpr (noc_mode == DM_DYNAMIC_NOC) {
                inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_NUM_ISSUED>(
                    noc_index, unit_count * write_reps);
                inc_noc_counter_val<proc_type, NocBarrierType::NONPOSTED_WRITES_ACKED>(
                    noc_index, unit_count * write_reps);
            } else {
                noc_nonposted_writes_num_issued[noc_index] += unit_count * write_reps;
                noc_nonposted_writes_acked[noc_index] += unit_count * write_reps;
            }
        }
    }

    {
        DeviceZoneScopedN("write_barrier");
        noc_async_write_barrier();
    }
}
