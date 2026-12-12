// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn's ring-joint SDPA compute kernel (transformer/sdpa/device/kernels/compute/ring_joint_sdpa.cpp)
// on its streaming path (sdpa_ring_v2), with the 1.0 kernel's compile-time args, runtime args and circular buffers.
// The K step is sdpa_streaming.h's. The ring adds (as 1.0):
//   - ring iteration r brings the K/V share of device ring_id (RingSDPAOpIndexer, advanced on every iteration,
//     active or not); K chunks starting past the sequence's end (logical_nt) are not sent and skipped; the chunk
//     holding the last key tile runs over its live tiles only, and when that tile is partial the writer's mask tile
//     (index 1 of cb_mask_in) is added onto it.
//   - m, L and U carry from one iteration to the next: with one Q chunk on the core in the A/B halves; with more,
//     the last K step of an iteration writes them to the writer's staging buffers (cb_out, cb_sum_out, and m
//     mirrored into cb_max_out) and the next iteration's first step reads them back (cb_prev_out, cb_sum_in,
//     cb_max_in). The last active iteration normalizes into cb_out.
//   - cb_signal: a page at the start of every Q chunk's last K step when the core has more than one Q chunk.
//   - Q is popped after each Q chunk with more than one Q chunk, else after the last iteration; K/V of padded
//     multicast slots and the reader's phase-alignment chunks are drained.
//   - with a logical-length tensor, the reader's derived page (cb_kv_pad_derived) carries logical_nt, the active
//     iteration mask and the partial column (read on unpack and shared with math and pack).
// Supported (the factory keeps 1.0 otherwise): streaming compute, non-causal, no joint Q/K/V, no chunked prefill,
// sliding window, KV-pad rotation, attention sink, latent V, K split, segmented accumulation, rotated Q split,
// grouped KV sources or dynamic local length; kv_local_padded_Nt a multiple of Sk_chunk_t; Sq_chunk_t even;
// Sk_chunk_t <= 16; a 16-bit Dest; float formats as named args.

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/ring_attention_rank_mapping.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/fused_op_indexer.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/ring_joint_derived_slots.hpp"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace sdpa_cfg
{
constexpr std::uint32_t Sq            = get_compile_time_arg_val(3);
constexpr std::uint32_t Sk            = get_compile_time_arg_val(4);
constexpr std::uint32_t DHt           = get_compile_time_arg_val(1);
constexpr std::uint32_t vDHt          = get_compile_time_arg_val(2);
constexpr std::uint32_t scale_fp32    = get_compile_time_arg_val(26);
constexpr std::uint32_t qk_subblock_w = get_compile_time_arg_val(17);
// 1.0's P V row group: ttnn::transformer::sdpa::streaming_qktv_h(out_subblock_h, out_subblock_w, 8, Sq).
constexpr std::uint32_t pv_rows = (get_compile_time_arg_val(23) == 1 && 2 * get_compile_time_arg_val(22) <= 8 && Sq >= 2) ? 2u : get_compile_time_arg_val(23);
constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("llk2_in_format");
constexpr llk::DataFormat im_format  = LLK2_FORMAT_ARG("llk2_im_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("llk2_out_format");
} // namespace sdpa_cfg

#include "tt_metal/tt-llk/llk2/kernels/sdpa_streaming.h"

namespace
{

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;
using sdpa_cfg::Sk;
using sdpa_cfg::Sq;

constexpr std::uint32_t kv_local_padded_Nt      = get_compile_time_arg_val(6);
constexpr std::uint32_t logical_n_compile       = get_compile_time_arg_val(7);
constexpr std::uint32_t num_local_k_chunks      = get_compile_time_arg_val(12);
constexpr std::uint32_t ring_size_ct            = get_compile_time_arg_val(15);
constexpr bool use_streaming_compute            = get_compile_time_arg_val(27) == 1;
constexpr std::uint32_t global_n_partial_col_ct = get_compile_time_arg_val(28);
constexpr bool has_logical_n_tensor             = get_compile_time_arg_val(47) == 1;
constexpr std::uint32_t cb_arg_offset           = 49;

static_assert(use_streaming_compute, "the 2.0 ring kernel ports the streaming path");
static_assert(
    get_compile_time_arg_val(30) == 0 && get_compile_time_arg_val(31) == 0 && get_compile_time_arg_val(32) == 0, "not ported: causal, balanced, zigzag");
static_assert(
    get_compile_time_arg_val(33) == 0 && get_compile_time_arg_val(13) == 0 && get_compile_time_arg_val(10) == 0, "not ported: chunked prefill, joint Q/K/V");
static_assert(
    get_compile_time_arg_val(35) == 0 && get_compile_time_arg_val(36) == 0 && get_compile_time_arg_val(37) == 0 && get_compile_time_arg_val(38) == 0 &&
        get_compile_time_arg_val(39) == 0 && get_compile_time_arg_val(48) == 0,
    "not ported: KV-pad rotation, latent V, attention sink, sliding window, KV metadata, joint length tensor");
static_assert(kv_local_padded_Nt % Sk == 0, "not ported: a local share that is not whole K chunks");
static_assert(
    get_named_compile_time_arg_val("ksplit_count") == 1 && get_named_compile_time_arg_val("seg_accum") == 0 &&
        get_named_compile_time_arg_val("dynamic_local_n") == 0,
    "not ported: K split, segmented accumulation, dynamic local length");
static_assert(get_ct_arg<kernel_compile_time_args.size() - 1>() == 0, "not ported: the rotated Q split");

// cb_mask_in: [neginf][global_n partial?] (no causal or sliding tiles on this path).
constexpr bool global_n_has_padding               = (logical_n_compile % (Sk * 32) != 0) || has_logical_n_tensor;
constexpr bool has_global_n_partial_tile          = ring_joint::partial_tile_present(global_n_partial_col_ct, has_logical_n_tensor);
constexpr std::uint32_t global_n_partial_tile_idx = has_global_n_partial_tile ? 1 : 0;
constexpr std::uint32_t total_mask_tiles          = 1 + (has_global_n_partial_tile ? 1 : 0);
constexpr const llk::Spec& unit_spec              = llk::l1_spec<32, 32, sdpa_cfg::im_format>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer q_in(get_compile_time_arg_val(cb_arg_offset + 0));
    DataflowBuffer k_in(get_compile_time_arg_val(cb_arg_offset + 1));
    DataflowBuffer v_in(get_compile_time_arg_val(cb_arg_offset + 2));
    DataflowBuffer mask_in(get_compile_time_arg_val(cb_arg_offset + 3));
    DataflowBuffer identity_scale_in(get_compile_time_arg_val(cb_arg_offset + 5));
    DataflowBuffer max_in(get_compile_time_arg_val(cb_arg_offset + 6));
    DataflowBuffer prev_out(get_compile_time_arg_val(cb_arg_offset + 7));
    DataflowBuffer col_identity_in(get_compile_time_arg_val(cb_arg_offset + 8));
    DataflowBuffer recip_scratch(get_compile_time_arg_val(cb_arg_offset + 9));
    DataflowBuffer sum_out(get_compile_time_arg_val(cb_arg_offset + 10));
    DataflowBuffer sum_in(get_compile_time_arg_val(cb_arg_offset + 11));
    DataflowBuffer signal(get_compile_time_arg_val(cb_arg_offset + 12));
    DataflowBuffer out(get_compile_time_arg_val(cb_arg_offset + 13));
    DataflowBuffer max_out(get_compile_time_arg_val(cb_arg_offset + 14));
    DataflowBuffer qk_im(get_compile_time_arg_val(cb_arg_offset + 15));
    DataflowBuffer out_im_A(get_compile_time_arg_val(cb_arg_offset + 16));
    DataflowBuffer out_im_B(get_compile_time_arg_val(cb_arg_offset + 17));
    DataflowBuffer max_A(get_compile_time_arg_val(cb_arg_offset + 18));
    DataflowBuffer max_B(get_compile_time_arg_val(cb_arg_offset + 19));
    DataflowBuffer sum_A(get_compile_time_arg_val(cb_arg_offset + 20));
    DataflowBuffer sum_B(get_compile_time_arg_val(cb_arg_offset + 21));
    DataflowBuffer exp_max_diff(get_compile_time_arg_val(cb_arg_offset + 22));

    std::uint32_t argidx                         = 0;
    const std::uint32_t global_q_start           = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t global_q_end             = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t q_per_core               = global_q_end - global_q_start;
    const std::uint32_t ring_size_runtime        = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t ring_index_runtime       = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t forward_writes_expected  = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t backward_writes_expected = get_arg_val<std::uint32_t>(argidx++);
    std::uint32_t logical_nt                     = get_arg_val<std::uint32_t>(argidx++);
    argidx += 4; // KV-pad rotation words (not on this path)
    std::uint32_t active_ring_iter_mask      = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t static_mcast_q_count = get_arg_val<std::uint32_t>(argidx++);

    std::uint32_t global_n_partial_col_live = global_n_partial_col_ct;
    if constexpr (has_logical_n_tensor)
    {
        // The reader's page of what follows from the length tensor: read on unpack, sent to math and pack.
        DataflowBuffer derived(get_compile_time_arg_val(cb_arg_offset + 23));
        derived.wait_front(1);
        logical_nt                = derived.read_tile_value<std::uint32_t>(0, ring_joint::kDerivedLogicalNt);
        active_ring_iter_mask     = derived.read_tile_value<std::uint32_t>(0, ring_joint::kDerivedActiveRingIterMask);
        global_n_partial_col_live = derived.read_tile_value<std::uint32_t>(0, ring_joint::kDerivedGlobalNPartialCol);
        derived.pop_front(1);
    }

    RingSDPAOpIndexer fused_op_indexer(ring_size_runtime, ring_index_runtime, forward_writes_expected, backward_writes_expected);

    // Pushed once by the writer, never popped (as 1.0): the reduce scaler, the column identity and the mask tiles.
    const auto scaler       = llk::peek_front<unit_spec>(identity_scale_in);
    const auto col_identity = llk::peek_front<unit_spec>(col_identity_in);
    if constexpr (global_n_has_padding)
    {
        mask_in.wait_front(total_mask_tiles);
    }
    const std::uint32_t partial_mask_addr = llk::read_address(mask_in) + global_n_partial_tile_idx * llk::tile_bytes(unit_spec);

    const sdpa2::Buffers bufs {&q_in, &k_in, &v_in, &qk_im, &exp_max_diff, &recip_scratch, &out};
    const sdpa2::Half half_A {&sum_A, &max_A, &out_im_A};
    const sdpa2::Half half_B {&sum_B, &max_B, &out_im_B};
    const sdpa2::Half staging_in {&sum_in, &max_in, &prev_out};
    sdpa2::Half acc_prev = half_A;
    sdpa2::Half acc_cur  = half_B;

    // A K chunk starting past the share's tiles or the sequence's end is not sent (1.0's try_skip_oob_kv).
    auto k_chunk_live = [&](const std::uint32_t ring_id, const std::uint32_t k_chunk)
    { return kv_chunk_starts_before_logical_end<false, false, kv_local_padded_Nt>(ring_id, k_chunk * Sk, logical_nt); };

    bool seen_active_iter = false;
    for (std::uint32_t ring_iter = 0; ring_iter < ring_size_ct; ++ring_iter)
    {
        const std::uint32_t padded_q_slots = static_mcast_q_count - q_per_core;
        const std::uint32_t ring_id        = ttnn::ring_attention_all_gather::tensor_rank_from_transport_rank<get_compile_time_arg_val(42)>(
            fused_op_indexer.get_next_ring_id_and_sync(),
            get_compile_time_arg_val(44),
            get_compile_time_arg_val(45),
            static_cast<ttnn::ccl::snake_ring::Orientation>(get_compile_time_arg_val(43)));
        if (((active_ring_iter_mask >> ring_iter) & 1u) == 0)
        {
            continue;
        }
        const bool is_first_active_iter = !seen_active_iter;
        seen_active_iter                = true;
        const bool is_last_ring_iter    = is_last_active_ring_iter(active_ring_iter_mask, ring_iter);

        // The chunk holding the share's last real key tile, when the sequence ends in this share.
        const std::int32_t global_nt_within = static_cast<std::int32_t>(logical_nt) - static_cast<std::int32_t>(ring_id * kv_local_padded_Nt);
        const bool global_n_within          = global_nt_within > 0 && global_nt_within <= static_cast<std::int32_t>(kv_local_padded_Nt);
        const std::uint32_t mask_chunk_id   = global_n_within ? static_cast<std::uint32_t>(global_nt_within - 1) / Sk : 0;
        const std::uint32_t valid_in_chunk  = global_n_within ? static_cast<std::uint32_t>(global_nt_within) - mask_chunk_id * Sk : Sk;
        const bool apply_partial_col        = global_n_within && global_n_partial_col_live > 0 && has_global_n_partial_tile;
        const bool needs_mask               = global_n_has_padding && global_n_within && (valid_in_chunk < Sk || apply_partial_col);

        std::uint32_t kv_chunks_in_iter = 0;
        for (std::uint32_t q = global_q_start; q < global_q_end; ++q)
        {
            std::uint32_t per_q_valid_kv = 0;
            for (std::uint32_t k = 0; k < num_local_k_chunks; ++k)
            {
                per_q_valid_kv += k_chunk_live(ring_id, k) ? 1 : 0;
            }
            sdpa2::Half q_prev              = acc_prev;
            sdpa2::Half q_cur               = acc_cur;
            const sdpa2::Half original_prev = q_prev;
            const bool restore_from_staging = q_per_core > 1 && !is_first_active_iter;
            if (restore_from_staging)
            {
                q_prev = staging_in;
            }
            std::uint32_t processed = 0;
            for (std::uint32_t k_chunk = 0; k_chunk < num_local_k_chunks; ++k_chunk)
            {
                if (!k_chunk_live(ring_id, k_chunk))
                {
                    continue;
                }
                ++processed;
                ++kv_chunks_in_iter;
                const bool is_first  = is_first_active_iter && processed == 1;
                const bool is_last_k = processed == per_q_valid_kv;
                const bool normalize = is_last_ring_iter && is_last_k;
                if (is_last_k && q_per_core > 1)
                {
                    signal.reserve_back(1);
                    signal.push_back(1);
                }
                const bool mask_chunk      = needs_mask && k_chunk == mask_chunk_id;
                const bool save_to_staging = is_last_k && !is_last_ring_iter && q_per_core > 1;
                sdpa2::StepArgs a {};
                a.first          = is_first;
                a.normalize      = normalize;
                a.out_dst        = save_to_staging ? &out : q_cur.out;
                a.sum_dst        = save_to_staging ? &sum_out : q_cur.sum;
                a.max_mirror     = save_to_staging ? &max_out : nullptr;
                a.active         = mask_chunk ? valid_in_chunk : Sk;
                a.stamp          = mask_chunk && apply_partial_col;
                a.mask_tile_addr = partial_mask_addr;
                sdpa2::step(bufs, q_prev, q_cur, a, scaler, col_identity);
                if (!is_first)
                {
                    llk::pop_front<sdpa2::stat_spec>(*q_prev.max);
                    llk::pop_front<sdpa2::stat_spec>(*q_prev.sum);
                }
                if (normalize)
                {
                    llk::pop_front<sdpa2::stat_spec>(*q_cur.max); // normalization consumed L and U
                }
                else
                {
                    if (save_to_staging)
                    {
                        q_cur.sum = &sum_out;
                    }
                    const sdpa2::Half t = q_prev;
                    q_prev              = q_cur;
                    q_cur               = t;
                    if (restore_from_staging && processed == 1)
                    {
                        q_cur = original_prev; // back to the scratch halves after the staged first step
                    }
                }
            }
            if (q_per_core > 1 || is_last_ring_iter)
            {
                llk::pop_front<sdpa2::q_spec>(q_in);
            }
            if (q_per_core == 1)
            {
                acc_prev = q_prev;
                acc_cur  = q_cur;
            }
            else if (!is_last_ring_iter)
            {
                llk::pop_front<sdpa2::stat_spec>(*q_prev.max); // m was mirrored into the staging max
            }
        }

        // Padded multicast slots: the reader pushes their K and V; drain them with a real Q chunk's skips.
        for (std::uint32_t slot = 0; slot < padded_q_slots; ++slot)
        {
            for (std::uint32_t k_chunk = 0; k_chunk < num_local_k_chunks; ++k_chunk)
            {
                if (!k_chunk_live(ring_id, k_chunk))
                {
                    continue;
                }
                llk::release(llk::wait_front<sdpa2::kt_spec>(k_in));
                llk::release(llk::wait_front<sdpa2::v_spec>(v_in));
                ++kv_chunks_in_iter;
            }
        }
        // The reader's phase-alignment K/V.
        for (std::uint32_t d = 0; d < dummy_kv_chunks_for_phase_alignment<false, false>(kv_chunks_in_iter); ++d)
        {
            llk::release(llk::wait_front<sdpa2::kt_spec>(k_in));
            llk::release(llk::wait_front<sdpa2::v_spec>(v_in));
        }
    }
}
