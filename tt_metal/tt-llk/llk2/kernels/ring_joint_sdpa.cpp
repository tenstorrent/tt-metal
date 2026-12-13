// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn's ring-joint SDPA compute kernel (transformer/sdpa/device/kernels/compute/ring_joint_sdpa.cpp)
// on its streaming path (sdpa_ring_v2), with the 1.0 kernel's compile-time args, runtime args and circular buffers.
// Each Q chunk's K chunks of a ring iteration run as one sdpa_pipeline.h pipeline (groups of two Q rows, P(cur) ||
// S(next) across K chunks, U in Dest; the factory adds the buffers llk2_cb_p and llk2_cb_m). The ring adds (as 1.0):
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

// The pack thread runs vec functions and packs only: keep its SFPU configured between calls of the same vec function
// (llk_lib/vec.h, opt-in LLK2_VEC_KEEP_CONFIGURED). LLK2_SDPA_NO_VEC_KEEP (experiment): configure on every call.
#if !defined(LLK2_SDPA_NO_VEC_KEEP) && !defined(LLK2_VEC_KEEP_CONFIGURED)
#define LLK2_VEC_KEEP_CONFIGURED 1
#endif
// Its packs share one base configuration (bf16 from a 16-bit Dest, tiled): keep the packer's configured state in parts
// (llk_lib/pack.h, opt-in LLK2_PACK_KEEP_BASE). LLK2_SDPA_NO_PACK_KEEP (experiment): configure in full on every pack.
#if !defined(LLK2_SDPA_NO_PACK_KEEP) && !defined(LLK2_PACK_KEEP_BASE)
#define LLK2_PACK_KEEP_BASE 1
#endif
// Its operands share one unpack base (bf16 32x32 tiles): keep the unpackers' configured state in parts, with no drain
// between ops (llk_lib/unpack.h, opt-in LLK2_UNPACK_KEEP_BASE). LLK2_SDPA_NO_UNPACK_KEEP (experiment): full configure.
#if !defined(LLK2_SDPA_NO_UNPACK_KEEP) && !defined(LLK2_UNPACK_KEEP_BASE)
#define LLK2_UNPACK_KEEP_BASE 1
#endif

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels/ring_attention_rank_mapping.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/fused_op_indexer.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/ring_joint_derived_slots.hpp"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#if defined(LLK2_SDPA_QZONES)
#include "api/debug/kernel_profiler.hpp" // measurement only (the factory's LLK2_SDPA_DEFINES)
#endif

namespace sdpa_cfg
{
constexpr std::uint32_t Sq            = get_compile_time_arg_val(3);
constexpr std::uint32_t Sk            = get_compile_time_arg_val(4);
constexpr std::uint32_t DHt           = get_compile_time_arg_val(1);
constexpr std::uint32_t vDHt          = get_compile_time_arg_val(2);
constexpr std::uint32_t scale_fp32    = get_compile_time_arg_val(26);
constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("llk2_in_format");
constexpr llk::DataFormat im_format  = LLK2_FORMAT_ARG("llk2_im_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("llk2_out_format");
} // namespace sdpa_cfg

#include "tt_metal/tt-llk/llk2/kernels/sdpa_pipeline.h"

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

    DataflowBuffer p_buf(get_named_compile_time_arg_val("llk2_cb_p"));
    DataflowBuffer m_buf(get_named_compile_time_arg_val("llk2_cb_m"));
#if defined(LLK2_SDPA_L_MATMUL)
    DataflowBuffer ones_buf(get_named_compile_time_arg_val("llk2_cb_ones"));
#else
    DataflowBuffer& ones_buf = m_buf; // unused
#endif
    sdpa3::Buffers bufs {&q_in, &k_in, &v_in, &qk_im, &p_buf, &m_buf, &exp_max_diff, &recip_scratch, &out, &signal, partial_mask_addr};
    if constexpr (sdpa3::l_on_fpu)
    {
        bufs.ones = &ones_buf;
        sdpa3::fill_ones(bufs, col_identity);
    }
    DataflowBuffer inv_buf(get_named_compile_time_arg_val("llk2_cb_inv"));
    bufs.inv                     = &inv_buf;
    const sdpa3::State halves[2] = {{&sum_A, &max_A, &out_im_A}, {&sum_B, &max_B, &out_im_B}};
    const sdpa3::State staging_in {&sum_in, &max_in, &prev_out};
    const sdpa3::State staging_out {&sum_out, &max_out, &out};
    std::uint32_t last_half = 1; // one Q chunk on the core: the half the last K chunk of the iteration wrote

    // A K chunk starting past the share's tiles or the sequence's end is not sent (1.0's try_skip_oob_kv). The live
    // chunks of a share are a prefix of it (their start tiles increase).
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

        std::uint32_t live = 0;
        while (live < num_local_k_chunks && k_chunk_live(ring_id, live))
        {
            ++live;
        }
        std::uint32_t kv_chunks_in_iter = 0;
        for (std::uint32_t q = global_q_start; q < global_q_end; ++q)
        {
            // State of chunk 0: none (first active iteration), the writer's staging (more than one Q chunk on the
            // core), or the half the previous iteration ended in. Chunk j writes half (base + j + 1) % 2, or the
            // staging when it ends a non-final iteration with more than one Q chunk on the core.
            const bool restore       = q_per_core > 1 && !is_first_active_iter;
            const std::uint32_t base = q_per_core == 1 && !is_first_active_iter ? last_half : 1;
            auto chunk_at            = [&](const std::uint32_t j)
            {
                const bool last      = j + 1 == live;
                const bool mask_here = needs_mask && j == mask_chunk_id;
                sdpa3::Chunk c {};
                c.active    = mask_here ? valid_in_chunk : Sk;
                c.first     = is_first_active_iter && j == 0;
                c.stamp     = mask_here && apply_partial_col;
                c.normalize = is_last_ring_iter && last;
                c.keep_m    = !c.normalize;
                c.signal    = last && q_per_core > 1;
                c.rd        = j == 0 && restore ? staging_in : halves[(base + j) % 2];
                c.wr        = last && !is_last_ring_iter && q_per_core > 1 ? staging_out : halves[(base + j + 1) % 2];
                return c;
            };
            if (live > 0)
            {
#if defined(LLK2_SDPA_QZONES)
                DeviceZoneScopedN("QC"); // measurement only: a zone per Q chunk and iteration
#endif
                sdpa3::q_chunk(bufs, live, chunk_at, scaler, col_identity);
            }
            kv_chunks_in_iter += live;
            last_half = (base + live) % 2;
            if (q_per_core > 1 || is_last_ring_iter)
            {
                llk::pop_front<sdpa3::q_spec>(q_in);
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
                llk::release(llk::wait_front<sdpa3::kt_spec>(k_in));
                llk::release(llk::wait_front<sdpa3::v_spec>(v_in));
                ++kv_chunks_in_iter;
            }
        }
        // The reader's phase-alignment K/V.
        for (std::uint32_t d = 0; d < dummy_kv_chunks_for_phase_alignment<false, false>(kv_chunks_in_iter); ++d)
        {
            llk::release(llk::wait_front<sdpa3::kt_spec>(k_in));
            llk::release(llk::wait_front<sdpa3::v_spec>(v_in));
        }
    }
}
