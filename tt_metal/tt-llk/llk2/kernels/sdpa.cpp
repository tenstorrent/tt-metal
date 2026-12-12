// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn's SDPA compute kernel (transformer/sdpa/device/kernels/compute/sdpa.cpp) on its streaming
// path (sdpa_standard_v2), with the 1.0 kernel's compile-time args, runtime args and circular buffers. The K step is
// sdpa_streaming.h's. Per Q chunk of this core: the K chunks in order, m / L / U ping-ponging between the A and B
// halves, the last one normalizing into cb_out; Q popped after its last K chunk.
// Supported (the factory keeps 1.0 otherwise): streaming compute, non-causal, no provided mask, no chunked prefill,
// no sliding window, no attention sink, no zigzag, no windowed narrowing, no K/V retention; a last K chunk narrower
// than Sk_chunk_t (valid_Skt) and its partial key tile (k_partial_col, the writer's mask tile) as 1.0's padded mask;
// Sq_chunk_t even; Sk_chunk_t <= 16; a 16-bit Dest; float formats as named args.

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace sdpa_cfg
{
constexpr std::uint32_t Sq            = get_compile_time_arg_val(3);
constexpr std::uint32_t Sk            = get_compile_time_arg_val(5);
constexpr std::uint32_t DHt           = get_compile_time_arg_val(1);
constexpr std::uint32_t vDHt          = get_compile_time_arg_val(2);
constexpr std::uint32_t scale_fp32    = get_compile_time_arg_val(21);
constexpr std::uint32_t qk_subblock_w = get_compile_time_arg_val(8);
// 1.0's P V row group: ttnn::transformer::sdpa::streaming_qktv_h(out_subblock_h, out_subblock_w, 8, Sq).
constexpr std::uint32_t pv_rows = (get_compile_time_arg_val(14) == 1 && 2 * get_compile_time_arg_val(13) <= 8 && Sq >= 2) ? 2u : get_compile_time_arg_val(14);
constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("llk2_in_format");
constexpr llk::DataFormat im_format  = LLK2_FORMAT_ARG("llk2_im_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("llk2_out_format");
} // namespace sdpa_cfg

#include "tt_metal/tt-llk/llk2/kernels/sdpa_streaming.h"

namespace
{

using sdpa_cfg::Sk;
constexpr std::uint32_t k_num_chunks  = get_compile_time_arg_val(6);
constexpr bool use_padded_mask        = get_compile_time_arg_val(19) == 1;
constexpr std::uint32_t valid_Skt     = get_compile_time_arg_val(25);
constexpr std::uint32_t k_partial_col = get_compile_time_arg_val(26);
constexpr std::uint32_t cb_arg_offset = 30;

static_assert(get_compile_time_arg_val(24) == 1, "the 2.0 SDPA kernel ports the streaming path");
static_assert(
    get_compile_time_arg_val(17) == 0 && get_compile_time_arg_val(18) == 0 && get_compile_time_arg_val(20) == 0,
    "not ported: causal, provided mask, chunked prefill");
static_assert(
    get_compile_time_arg_val(22) == 0 && get_compile_time_arg_val(23) == 0 && get_compile_time_arg_val(27) == 0 && get_compile_time_arg_val(28) == 0 &&
        get_compile_time_arg_val(29) == 0,
    "not ported: sliding window, attention sink, zigzag, windowed narrowing, K/V retention");

// The last K chunk: its live tiles, and the partial key tile's mask (1.0's padded-mask path, sdpa_standard_v2).
constexpr std::uint32_t padded_k_tiles = (Sk - (valid_Skt % Sk)) % Sk;
constexpr std::uint32_t last_chunk_Sk  = Sk - padded_k_tiles;
constexpr bool partial_mask            = use_padded_mask && k_partial_col > 0;
constexpr std::uint32_t last_active    = []
{
    if constexpr (partial_mask)
    {
        constexpr std::uint32_t first = valid_Skt > Sk ? ((valid_Skt - 1) / Sk) * Sk : 0;
        return valid_Skt - first;
    }
    return last_chunk_Sk;
}();
constexpr std::uint32_t partial_mask_tile_idx = 1; // [neginf][partial] (no causal or sliding tiles)
constexpr const llk::Spec& unit_spec          = llk::l1_spec<32, 32, sdpa_cfg::im_format>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer q_in(get_compile_time_arg_val(cb_arg_offset + 0));
    DataflowBuffer k_in(get_compile_time_arg_val(cb_arg_offset + 1));
    DataflowBuffer v_in(get_compile_time_arg_val(cb_arg_offset + 2));
    DataflowBuffer identity_scale_in(get_compile_time_arg_val(cb_arg_offset + 5));
    DataflowBuffer col_identity_in(get_compile_time_arg_val(cb_arg_offset + 6));
    DataflowBuffer recip_scratch(get_compile_time_arg_val(cb_arg_offset + 8));
    DataflowBuffer out(get_compile_time_arg_val(cb_arg_offset + 9));
    DataflowBuffer qk_im(get_compile_time_arg_val(cb_arg_offset + 10));
    DataflowBuffer out_im_A(get_compile_time_arg_val(cb_arg_offset + 11));
    DataflowBuffer out_im_B(get_compile_time_arg_val(cb_arg_offset + 12));
    DataflowBuffer max_A(get_compile_time_arg_val(cb_arg_offset + 13));
    DataflowBuffer max_B(get_compile_time_arg_val(cb_arg_offset + 14));
    DataflowBuffer sum_A(get_compile_time_arg_val(cb_arg_offset + 15));
    DataflowBuffer sum_B(get_compile_time_arg_val(cb_arg_offset + 16));
    DataflowBuffer exp_max_diff(get_compile_time_arg_val(cb_arg_offset + 17));

    const std::uint32_t q_count = get_arg_val<std::uint32_t>(5);

    const auto scaler               = llk::peek_front<unit_spec>(identity_scale_in);
    const auto col_identity         = llk::peek_front<unit_spec>(col_identity_in);
    std::uint32_t partial_mask_addr = 0;
    if constexpr (partial_mask)
    {
        DataflowBuffer mask_in(get_compile_time_arg_val(cb_arg_offset + 3));
        mask_in.wait_front(2);
        partial_mask_addr = llk::read_address(mask_in) + partial_mask_tile_idx * llk::tile_bytes(unit_spec);
    }

    const sdpa2::Buffers bufs {&q_in, &k_in, &v_in, &qk_im, &exp_max_diff, &recip_scratch, &out};
    for (std::uint32_t q = 0; q < q_count; ++q)
    {
        sdpa2::Half prev {&sum_A, &max_A, &out_im_A};
        sdpa2::Half cur {&sum_B, &max_B, &out_im_B};
        for (std::uint32_t k_chunk = 0; k_chunk < k_num_chunks; ++k_chunk)
        {
            const bool is_first = k_chunk == 0;
            const bool is_last  = k_chunk == k_num_chunks - 1;
            sdpa2::StepArgs a {};
            a.first          = is_first;
            a.normalize      = is_last;
            a.out_dst        = cur.out;
            a.sum_dst        = cur.sum;
            a.max_mirror     = nullptr;
            a.active         = is_last ? last_active : Sk;
            a.stamp          = partial_mask && is_last;
            a.mask_tile_addr = partial_mask_addr;
            sdpa2::step(bufs, prev, cur, a, scaler, col_identity);
            if (!is_first)
            {
                llk::pop_front<sdpa2::stat_spec>(*prev.max);
                llk::pop_front<sdpa2::stat_spec>(*prev.sum);
            }
            if (is_last)
            {
                llk::pop_front<sdpa2::stat_spec>(*cur.max);
            }
            else
            {
                const sdpa2::Half t = prev;
                prev                = cur;
                cur                 = t;
            }
        }
        llk::pop_front<sdpa2::q_spec>(q_in);
    }
}
