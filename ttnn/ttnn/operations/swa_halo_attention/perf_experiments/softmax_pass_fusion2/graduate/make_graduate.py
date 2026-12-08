"""Builds graduate/swa_halo_attention_compute.cpp = the real op's compute kernel + the recommended softmax_pass_fusion2
variant (kvzero + kvearly + maskip + recipc), with no variant #ifs. usage: python3 make_graduate.py <real kernel> <out>"""
import sys

s = open(sys.argv[1]).read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


rep(
    """//   qk   : S[HB x 5] = Q[HB x 6] K_w^T          one matmul_block (in1 = the resident K rows, stored [dt][row] so
//                                                 the window is a base offset; transposed tiles), TileRowMajor out
//   mask : SM[:, 1..4] = S + M                    (mask row shared by the heads: zero / diag / full -inf)
//          SM[:, 0]    = S * Z + msink[type][h]   Z zeroes column 0; msink = FIRST0 / FULL0 (col 0 = 0) + sink_h /
//                                                 scale at column 0 (built once per head at startup)""",
    """//   kzero: K[p0-128] = 0, V[p0-128] = 0          row 0 of key tile 0's K and V tiles (the dead sink key), zeroed in
//                                                 L1 by the unpack thread once per query tile (see zero_tile_row0):
//                                                 S column 0 is then exactly 0 and the sink weight multiplies a zero V
//                                                 row, so no S * Z and no zeroing of P's column 0
//   qk   : SM[HB x 5] = Q[HB x 6] K_w^T         one matmul_block (in1 = the resident K rows, stored [dt][row] so
//                                                 the window is a base offset; transposed tiles), TileRowMajor out
//   mask : in place on SM, only the key tiles whose mask is not all zero:
//          SM[:, 0] += msink[type][h]            msink = FIRST0 / FULL0 (col 0 = 0) + sink_h / scale at column 0
//          SM[:, 4] += DIAG; SM[:, 1..3] += M    the latter only when key tile 0 lies before position 0 (FULL masks)""",
)
rep(
    """//   zero : P[:, 0] column 0 -> 0                  so the sink weight does not reach PV (raw LLK, see C-ZERO)
""",
    "",
)
rep(
    """//   cb_sm: written by two chains at strided positions (TileAddressing::Strided requires caller reserve / push);""",
    """//   cb_sm: packed by the QK, then fixed up in place (raw, see C-MASK);""",
)

rep(
    """constexpr uint32_t MAX_BAND = 32;

}  // namespace""",
    """constexpr uint32_t MAX_BAND = 32;

// RAW L1 stores on the unpack thread (no compute API / kernel_lib helper writes part of a tile in L1): zero row 0 of a
// bf16 32x32 tile = face 0 row 0 (bytes 0..31) + face 1 row 0 (bytes 512..543). The callers guarantee the last unpack
// that reads the tile's old row has executed (the unpack thread has since waited on tiles packed from later unpacks);
// the read-back retires the stores before the next unpack is issued.
template <uint32_t cb>
ALWI void zero_tile_row0(uint32_t tile_index) {
    UNPACK({
        volatile uint32_t* t =
            reinterpret_cast<volatile uint32_t*>(ckernel::get_tile_l1_byte_address(get_operand_id(cb), tile_index));
        for (uint32_t j = 0; j < 8; ++j) {
            t[j] = 0;
            t[128 + j] = 0;
        }
        (void)t[128 + 7];
    })
}

}  // namespace""",
)

rep(
    """    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        {
            MaybeDeviceZoneScope("C-WAIT-K");
            k_buf.wait_front((b + win) * d_t);  // V is waited right before PV (the reader streams it last)
        }""",
    """    [[maybe_unused]] bool k_zeroed = false;  // this tile's K row 0 was zeroed during the previous tile (same run)
    for (uint32_t i = 0; i < band; ++i) {
        const uint32_t b = base[i];
        [[maybe_unused]] bool v_zeroed = false;
        {
            MaybeDeviceZoneScope("C-WAIT-K");
            k_buf.wait_front((b + win) * d_t);  // V is waited right before PV (the reader streams it last)
        }
#if !defined(SWA_ABL_COMPUTE)
        // Row b is key tile 0 of this query tile only: later tiles of the band start past it (a run advances one row
        // per tile, a new run reads new rows). The previous tile's QK (row b was its key tile 1) has been unpacked:
        // the unpack thread has since waited on its exp's max tiles. A leader's NoC copy of row b into its follower
        // may read the zeroed row; harmless, the follower zeroes the same row itself after that copy has landed.
        if (!k_zeroed) {
            for (uint32_t dt = 0; dt < d_t; ++dt) {
                zero_tile_row0<cb_k>(dt * r_max + b);
            }
        }
        k_zeroed = false;
#endif""",
)

rep(
    """                    q_buf,
                    k_buf,
                    s_buf,
                    s_buf,
                    MatmulBlockShape::of(1, win, hb, 1, d_t, 1),""",
    """                    q_buf,
                    k_buf,
                    sm_buf,
                    sm_buf,
                    MatmulBlockShape::of(1, win, hb, 1, d_t, 1),""",
)

i = s.index("""            // ---- variant deadcol: the sink rides in column 0 of key tile 0""")
j = s.index(
    """            {
                MaybeDeviceZoneScope("C-MAX");"""
)
s = (
    s[:i]
    + """            // RAW compute API (bypasses eltwise_chain: it has no in-place / pack-to-index form): the QK packed S
            // straight into cb_sm; only the key tiles whose mask is not all zero are fixed up in place: tile 0
            // (+ msink: column 0 of S is exactly 0, K row 0 zeroed), tile 4 (+ DIAG), tiles 1..3 only when key tile 0
            // lies before position 0 (FULL masks possible; the reader's zero masks make the extra adds exact).
            // cb_sm holds exactly hb * win pages, so after a pop + reserve both pointers are back on the same tiles;
            // a pack to index p only follows the math that consumed p's unpack, so the early pop is safe.
            {
                MaybeDeviceZoneScope("C-MASK");
                static_assert(hb <= 4, "one key column of hb tiles per fp32 half-sync DEST window");
                const bool full = (full0_bits >> i) & 1u;
                const uint32_t ps = (full ? heads_per_core : 0u) + blk * hb;
                mask_buf.wait_front(win);
                sm_buf.wait_front(hb * win);
                reconfig_data_format(cb_sm, cb_psink);
                pack_reconfig_data_format(cb_sm);
                add_init(cb_sm, cb_psink);
                tile_regs_acquire();
                for (uint32_t h = 0; h < hb; ++h) {
                    add_tiles(cb_sm, cb_psink, h * win, ps + h, h);
                }
                tile_regs_commit();
                sm_buf.pop_front(hb * win);
                sm_buf.reserve_back(hb * win);
                tile_regs_wait();
                for (uint32_t h = 0; h < hb; ++h) {
                    pack_tile<true>(h, cb_sm, h * win);
                }
                tile_regs_release();
                reconfig_data_format_srcb(cb_psink, cb_mask);
                add_init(cb_sm, cb_mask);
                for (uint32_t j = full ? 1u : win - 1; j < win; ++j) {
                    tile_regs_acquire();
                    for (uint32_t h = 0; h < hb; ++h) {
                        add_tiles(cb_sm, cb_mask, h * win + j, j, h);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t h = 0; h < hb; ++h) {
                        pack_tile<true>(h, cb_sm, h * win + j);
                    }
                    tile_regs_release();
                }
                sm_buf.push_back(hb * win);
            }
"""
    + s[j:]
)

rep(
    """            {
                MaybeDeviceZoneScope("C-SUM");""",
    """            // The unpack thread zeroes here while it waits for the exp output anyway. It has passed the exp's wait on
            // cb_max, so every unpack issued before the max (this tile's QK, the previous tile's PV) has executed.
            // Only rows already resident: this tile's V row 0 when the tile continues the previous tile's run (it was
            // that tile's key tile 1), the next tile's K row 0 when it continues this run (it is this key tile 1).
            if (blk == 0 && i > 0 && b == base[i - 1] + 1) {
                for (uint32_t vt = 0; vt < v_t; ++vt) {
                    zero_tile_row0<cb_v>(b * v_t + vt);
                }
                v_zeroed = true;
            }
            if (blk == num_blocks - 1 && i + 1 < band && base[i + 1] == b + 1) {
                for (uint32_t dt = 0; dt < d_t; ++dt) {
                    zero_tile_row0<cb_k>(dt * r_max + b + 1);
                }
                k_zeroed = true;
            }
            {
                MaybeDeviceZoneScope("C-SUM");""",
)
rep(
    """                        recip_tile(dst_idx);""",
    """                        recip_tile(dst_idx, VectorMode::C);  // faces 0 / 2: the norm reads column 0 only""",
)

i = s.index("""            // RAW LLK (bypasses eltwise_chain): zero column 0 of P's key tile 0 in place""")
end = """                p_buf.push_back(hb * win);
            }
"""
j = s.index(end, i) + len(end)
s = s[:i] + s[j:]

rep(
    """                v_buf.wait_front((b + win) * v_t);
            }""",
    """                v_buf.wait_front((b + win) * v_t);
            }
#if !defined(SWA_ABL_SOFTMAX)
            if (blk == 0 && !v_zeroed) {  // new run (or first tile): row b just arrived; nothing has read it yet
                for (uint32_t vt = 0; vt < v_t; ++vt) {
                    zero_tile_row0<cb_v>(b * v_t + vt);
                }
            }
#endif""",
)
rep(
    """#if defined(SWA_ABL_SOFTMAX)
                    s_buf,
#else""",
    """#if defined(SWA_ABL_SOFTMAX)
                    sm_buf,
#else""",
)
rep(
    "    constexpr uint32_t cb_s = get_compile_time_arg_val(9);\n",
    "    [[maybe_unused]] constexpr uint32_t cb_s = get_compile_time_arg_val(9);  // unused: the QK packs into cb_sm\n",
)
rep("sinkt_buf(cb_sinkt), s_buf(cb_s);", "sinkt_buf(cb_sinkt);")
rep(
    "compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);",
    "compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_sm);",
)
open(sys.argv[2], "w").write(s)
