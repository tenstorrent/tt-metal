"""Generates k_runs/gen_repeat_shard_gather.cpp from k_state's (replaces the page loop with a run loop)."""
import sys
from pathlib import Path

here = Path(__file__).parent
s = (here / "k_state/gen_repeat_shard_gather.cpp").read_text()
start = s.index("    uint32_t out_digit[num_dims], x_digit[num_dims];")
end = s.index("    count_reads(issued);")
new = """    uint32_t out_digit[num_dims], x_digit[num_dims];
    uint32_t x_id = 0;
    uint32_t next_id = 0xFFFFFFFFu;  // the id the odometer currently points at

    constexpr bool one_packet = stick_bytes <= NOC_MAX_BURST_SIZE;
    static_assert(one_packet, "k_runs probe: one-packet sticks only");
    uint32_t cur_coord = 0xFFFFFFFFu;
    uint32_t issued = 0;
    // Command word, MID (0: on-chip) and length once; the coordinate is written when the source core changes.
    ncrisc_noc_read_set_state<noc_mode, true /*one_packet*/>(noc_index, read_cmd_buf, 0, stick_bytes);

    // Out pages: runs of consecutive page ids at consecutive L1 slots (a whole height shard is one run).
    const bool out_runs = unit_stride(out_accessor);
    constexpr uint32_t L = num_dims - 1;

    const uint32_t shard_volume = out_accessor.dspec().shard_volume();
    const uint32_t slice_begin = shard_volume * part / num_parts;
    const uint32_t slice_end = shard_volume * (part + 1) / num_parts;
    // An empty slice (a shard of fewer pages than RISCs) has nothing to do: shard_pages(id, 0, 0) would walk the
    // whole shard.
    const uint32_t shards_here = slice_begin < slice_end ? shard_count : 0;
    for (uint32_t s = 0; s < shards_here; ++s) {
        const uint32_t shard_id = shard_first + s * shard_step;
        auto pages = out_accessor.shard_pages(shard_id, slice_begin, slice_end);
        auto it = pages.begin();
        const auto it_end = pages.end();
        while (it != it_end) {
            const auto& page = *it;
            const uint32_t id = page.page_id();
            uint32_t n = 1;
            if (out_runs) {
                n = out_accessor.num_contiguous_pages(id);
                const uint32_t left = slice_end - page.page_in_shard();
                n = n < left ? n : left;
            }
            if (id != next_id) {
                uint32_t rem = id;
                x_id = 0;
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    const uint32_t q = rem / dim_out[k];
                    out_digit[k] = rem - q * dim_out[k];
                    rem = q;
                    x_digit[k] = out_digit[k] % dim_in[k];
                    x_id += x_digit[k] * x_stride[k];
                }
            }
            // The out page is resident in this core's L1: the low bits of its NoC address are the L1 address.
            uint32_t dst = static_cast<uint32_t>(page.noc_addr());
            const uint32_t run = n;
            while (n > 0) {
                // Sub-run: out pages whose x pages are consecutive ids (up to the wrap of the innermost x digit)
                // and contiguous in x's bank.
                uint32_t m = dim_in[L] - x_digit[L];
                m = m < n ? m : n;
                uint64_t src;
                if (x_id >= run_first && x_id < run_end) {
                    src = run_src + static_cast<uint64_t>(x_id - run_first) * x_page_size;
                } else {
                    src = x_accessor.get_noc_addr(x_id);
                    if (x_runs && m > 1) {
                        run_first = x_id;
                        run_end = x_id + contiguous_run(x_accessor, x_id);
                        run_src = src;
                    } else {
                        run_first = run_end = 0;
                    }
                }
                if (x_id >= run_first && x_id < run_end) {
                    const uint32_t r = run_end - x_id;
                    m = m < r ? m : r;
                } else {
                    m = 1;
                }
                const uint32_t coord = static_cast<uint32_t>(src >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                if (coord != cur_coord) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, coord);
                    cur_coord = coord;
                }
                uint32_t src_lo = static_cast<uint32_t>(src);
                for (uint32_t p = 0; p < m; ++p) {
                    for (uint32_t c = 0; c < rep_w; ++c) {
                        issue_read(src_lo, dst + c * stick_bytes);
                    }
                    src_lo += x_page_size;
                    dst += out_page_size;
                }
                issued += m * rep_w;
                n -= m;
                // Advance the odometer by m: m - 1 steps inside the innermost digit (no wrap), then one full step.
                x_digit[L] += m - 1;
                out_digit[L] += m - 1;
                x_id += (m - 1) * x_stride[L];
                for (int32_t k = num_dims - 1; k >= 0; --k) {
                    ++out_digit[k];
                    if (++x_digit[k] == dim_in[k]) {
                        x_digit[k] = 0;
                        x_id -= (dim_in[k] - 1) * x_stride[k];
                    } else {
                        x_id += x_stride[k];
                    }
                    if (out_digit[k] < dim_out[k]) {
                        break;
                    }
                    out_digit[k] = 0;
                }
            }
            next_id = id + run;
            it += run;
        }
    }
"""
s = s[:start] + new + s[end:]
s = s.replace(
    "    uint32_t run_first = 0, run_end = 0, last_miss = 0xFFFFFFFEu;",
    "    uint32_t run_first = 0, run_end = 0;",
)
(here / "k_runs/gen_repeat_shard_gather.cpp").write_text(s)
print("ok")
