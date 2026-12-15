// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexer_score_nanobind.hpp"

#include <string>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "indexer_score.hpp"

namespace ttnn::operations::bringup::ds41::indexer_score::detail {

void bind_indexer_score(nb::module_& mod) {
    nb::class_<IndexerScoreProgramConfig>(mod, "IndexerScoreProgramConfig")
        .def(
            nb::init<std::size_t, std::size_t, std::size_t, std::size_t, std::size_t, bool>(),
            nb::kw_only(),
            nb::arg("q_chunk_size") = 32,
            nb::arg("k_chunk_size") = 32,
            nb::arg("head_group_size") = 1,
            nb::arg("max_grid_x") = 0,
            nb::arg("max_grid_y") = 0,
            nb::arg("ccl_beyond_grid") = false)
        .def_rw("q_chunk_size", &IndexerScoreProgramConfig::q_chunk_size)
        .def_rw("k_chunk_size", &IndexerScoreProgramConfig::k_chunk_size)
        .def_rw("head_group_size", &IndexerScoreProgramConfig::head_group_size)
        .def_rw("max_grid_x", &IndexerScoreProgramConfig::max_grid_x)
        .def_rw("max_grid_y", &IndexerScoreProgramConfig::max_grid_y)
        .def_rw("ccl_beyond_grid", &IndexerScoreProgramConfig::ccl_beyond_grid)
        // Value repr (bring-up fork change): the fork-call capture records non-tensor arguments by str(), so the
        // default "<... object at 0x...>" made every captured call signature differ from run to run.
        .def("__repr__", [](const IndexerScoreProgramConfig& c) {
            return "IndexerScoreProgramConfig(q_chunk_size=" + std::to_string(c.q_chunk_size) +
                   ", k_chunk_size=" + std::to_string(c.k_chunk_size) +
                   ", head_group_size=" + std::to_string(c.head_group_size) +
                   (c.max_grid_x || c.max_grid_y ? ", max_grid_x=" + std::to_string(c.max_grid_x) +
                                                       ", max_grid_y=" + std::to_string(c.max_grid_y)
                                                 : std::string{}) +
                   (c.ccl_beyond_grid ? std::string(", ccl_beyond_grid=True") : std::string{}) + ")";
        });

    ttnn::bind_function<"ring_indexer_score", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        Ring-fused DeepSeek-V3.2 DSA / GLM-5 lightning-indexer scorer.

        Identical score semantics to ``indexer_score_dsa`` but SUBSUMES the SP all-gather: rather than the
        caller pre-gathering K, it takes this chip's LOCAL K shard ``k_local`` [B,1,sll,D] (the all-gather
        input) plus a pre-allocated ``k`` persistent buffer (the gather output). In indexed-cache mode,
        ``k_local`` may be a multi-slot ND-sharded cache and ``k`` is batch-1 scratch; only the selected slot
        and the complete block-cyclic slabs touched by ``kv_len`` are gathered. One program
        co-schedules the ring_attention all-gather with the indexer compute so fabric transport overlaps
        scoring; the reader gates each K band on ONLY the SP shards that band touches, so it scores already-
        arrived shards while farther slabs are still in flight. DSA only -- there is no fused MSA variant.

        Trace-safe capture: pass ``cache_batch_idx_tensor`` (a 1-element uint32 ROW_MAJOR DRAM tensor holding
        the USER id) instead of ``cache_batch_idx``, together with ``index_cache_num_layers`` /
        ``index_cache_layer_idx``; the reader recomposes the flat slot on-device. A host ``cache_batch_idx``
        is re-patched per dispatch and a replay never re-runs that patch, so every replay would score
        against the slot that was live at capture time.

        For trace replay, ``chunk_start_idx_tensor`` supplies the dynamic chunk position on-device. It must
        be a 1-element UINT32 row-major DRAM tensor and requires block-cyclic layout. Do not also provide
        ``chunk_start_idx`` or ``kv_len``; the kernel derives ``kv_len`` from the tensor value.

        ``valid_end_tensor`` (optional, requires ``chunk_start_idx_tensor``) carries this chunk's REAL token
        end. Without it the derived ``kv_len`` is the end of the PADDED window, so a partial final chunk
        scores key columns the request never wrote -- causally masked for real query rows, but not for pad
        rows, whose top-k then diverges from the host-scalar path's. Supply it and the kernel caps the bound
        at ``ceil32(valid_end)``, reproducing the scalar bound exactly and narrowing the scored extent. Pass
        the same bound to ``topk_large_indices`` or the two drift: a looser score with a tighter top-k drops
        real keys, the reverse ranks a stale tail.

        Args:
            q: [B, Hi, Sq, D] bf16/bfp8_b tiled (post non-interleaved RoPE); see indexer_score_dsa
            k: [B, 1, T, D] bf16/bfp8_b tiled PERSISTENT all-gather OUTPUT buffer, T = sp*sll. B must be 1
                when cache_batch_idx is set; the gather fills remote SP shards in place
            weights: [B, 1, Sq, Hi] bf16 tiled learned per-head gates (scale pre-folded)
            k_local: [B, 1, sll, D] bf16/bfp8_b tiled, interleaved or ND-sharded DRAM -- this chip's SP
                shard and the all-gather INPUT; sll = T/sp; must match k's dtype
            ag_multi_device_global_semaphore: list of the all-gather's out-ready global semaphores; requires
                >= 2 (the forward and backward ring directions)
            cluster_axis: optional mesh axis that is the SP ring -- both the gather axis and the causality
                axis. Pass 0 or 1 for the existing independent axis-ring mode. Explicit None selects one
                direct-neighbor snake ring over the complete 2D mesh; tensor shards and causal ranks remain
                in canonical row-major mesh order. The keyword is required even though its value is optional.
            topology: ttnn.Topology -- ttnn.Topology.Linear (non-torus grid) or ttnn.Topology.Ring for an
                axis ring. Complete-mesh mode requires ttnn.Topology.Ring.
            num_links: int, fabric links for the gather (default 1)
            ag_sub_device_id: optional ttnn.SubDeviceId scoping the AG worker cores (kept disjoint from the
                compute grid so transport and compute cores do not collide)
            chunk_start_idx: optional int, rank 0's global query start; see indexer_score_dsa
            key_compression_ratio: 1 (default) for legacy DSA, or 2 / 4 for compressed keys (2: bring-up fork).
                Query/chunk geometry is in token units; k, k_local, output width, and
                kv_len are compressed-key rows.
            program_config: IndexerScoreProgramConfig work-unit knobs; see indexer_score_dsa.
                head_group_size must be 0 (all Hi resident) or Hi -- head streaming is not supported here
            compute_kernel_config: optional DeviceComputeKernelConfig: math_fidelity, and opt-in
                fp32_dest_acc_en=True (bring-up fork; fp32 q.k / gate MAC / accumulator, bf16 output) as in
                indexer_score_dsa; dst_full_sync_en must stay false
            cache_batch_idx: optional int selecting one k_local cache slot; only that slot is gathered into
                k slot 0. See indexer_score_dsa.
            kv_len: optional int, valid tile-aligned key prefix in (0, T]. With block-cyclic K, transport is
                bounded to the complete per-rank slabs touched by this prefix.
            seq_subshard_axis: optional int, 2D SP×TP -- the (TP) mesh axis the query rows are ALSO block-cyclic
                sub-sharded over, on top of the SP shard. The K cache stays SP-sharded + TP-replicated (the ring
                AG still gathers along cluster_axis), so only the causal query geometry gains the tp_rank*Sq
                sub-offset. nullopt = query sharded on the SP axis only. Must be unset in complete-mesh mode.
                See indexer_score_dsa.
            block_cyclic_sp_axis: optional int, mesh axis the cache was striped over; MUST equal cluster_axis;
                see indexer_score_dsa. Must be unset in complete-mesh mode because all devices are SP ranks.
            block_cyclic_chunk_local: optional int, per-shard chunk length. Axis mode requires it together with
                block_cyclic_sp_axis. It is expressed in query-token rows (physical K chunk is divided by
                key_compression_ratio). In complete-mesh mode pass this argument alone; SP is the complete mesh
                size and the value must equal q's local sequence length Sq. Leaving it unset selects contiguous
                K placement.
            block_cyclic_cache_tp_sharded: optional bool (default False). KV dedup: the K cache is striped
                across ALL sp*tp devices (linear chip = sp_coord*tp + tp_coord), so the invP key remap
                decodes (sp*tp, block_cyclic_chunk_local/tp) while the causal geometry stays on the query
                pair (sp, block_cyclic_chunk_local). Requires block_cyclic_sp_axis, and a per-stripe chunk
                that is tile-aligned. k_local must hold whole stripes. See indexer_score_dsa.
            full_mesh_outer_axis: optional int (default 0). ``cluster_axis=None`` only: the mesh axis that is
                outermost in the K-ownership and causal rank order, ``0`` row-major, ``1`` column-major. Pass
                the SP axis when Q, K and the cache are SP-major (e.g. a TP-deduplicated cache, SP on axis 1).
            block_max_output: optional [B, 1, Sq, T/32] BFLOAT16 row-major DRAM tensor that also receives the
                maximum of each 32-key block of every score row, the block maxima ``topk_large_indices`` takes
                as ``block_max_tensor``. Entries past kv_len/32 are not written.
            block_max_from_length: optional int (default 0). block_max_output is written only for dispatches whose
                valid length, rounded up to whole tiles, is at least this: the length from which its consumer reads
                it (topk_large_indices' two-level cutover). Decided on device, so a traced replay follows it.

            natural_query_blocks: optional bool (default False; bring-up fork option). True: the queries are
                NATURAL contiguous blocks of the chunk at any tile-aligned start -- the device at SP rank d and
                seq_subshard (TP) rank c holds positions chunk_start_idx + d*block_cyclic_chunk_local + c*Sq +
                [0, Sq) -- while the keys keep the block-cyclic cache layout (position-based remap). Linear causal
                diagonal, no rotation or straddle. Needs block_cyclic_sp_axis / block_cyclic_chunk_local, an
                axis ring (cluster_axis set) and the host-scalar chunk_start_idx. False = the rotation-exact
                geometry of a mid-slab start (the source's).
            block_keys: optional int (default 0; bring-up fork block epilogue). > 0 exactly when block_bias or
                block_max_out is given: blocks of block_keys adjacent logical keys (block b = keys
                [b * block_keys, (b + 1) * block_keys)), a divisor of 32. The writer applies them to the
                untilized scores before they go out.
            block_bias: optional [1, 1, Sq, NB] bf16 TILE DRAM tensor (bring-up fork; NB * block_keys >= T,
                NB a multiple of 32), read: every score of a block whose bias is nonzero (-inf) is written -inf;
                0 keeps it (a candidate mask: score + bias for bias in {0, -inf}).
            block_max_out: optional [1, 1, Sq, NBm] fp32 ROW_MAJOR DRAM tensor (bring-up fork; NBm * block_keys
                >= T, NBm a multiple of 4, block_keys <= 8), written in place: column b = the max of block b's
                written (biased) bf16 scores, exactly widened to fp32, for the blocks of the first kv_len keys;
                later columns untouched.
            block_max_pin: optional bool (default False; needs block_max_out): +inf in block_max_out at each
                query's own block (the block of its newest visible key, (pos + 1) // ratio - 1).
            natural_query_rows: optional int (default 0 = block_cyclic_chunk_local; bring-up fork, P.31; needs
                natural_query_blocks): the query tokens per SP rank when the queries' chunk is not the key cache's
                (a small chunk scoring keys a larger chunk wrote): device (d, c) holds positions chunk_start_idx +
                d*natural_query_rows + c*Sq + [0, Sq). Tile-aligned, >= Sq.
            natural_query_lane_lo, natural_query_lane_hi: optional ints (default 0, 0 = off; bring-up fork,
                deepseek_v41_flash_d_p PB.3A packed prefill; needs natural_query_blocks): the chunk tokens [lo, hi)
                are one lane whose queries start at chunk_start_idx: a device whose natural chunk offset
                off = d*rows + c*Sq lies in [lo, hi) holds positions chunk_start_idx + (off - lo) + [0, Sq); the
                other devices keep chunk_start_idx + off (another lane's rows; the caller ignores them). Runtime
                values (no new program).
            lane_rows, lane_starts, lane_kv_lens, lane_buffer, k_extra, k_local_extra: optional (default 0 / empty
                = off; bring-up fork, deepseek_v41_flash_d_p PB.3A: ONE ring call over every lane of a packed
                chunk; needs natural_query_blocks): lane l = chunk tokens [l lane_rows, (l + 1) lane_rows); a device
                of lane l scores at chunk start lane_starts[l] with kv_len lane_kv_lens[l] against the keys of buffer
                lane_buffer[l] (0: k / k_local, i: k_extra[i - 1] / k_local_extra[i - 1]); the ring gathers every
                buffer's k_local (up to 8); kv_len must be the largest lane's. The lane values are runtime values.
            lane_own_extent: optional bool (default False = every lane buffer gathered to kv_len, the largest
                lane's; bring-up fork, deepseek_v41_flash_d_p PB.3M): each lane buffer gathered only to the largest
                kv_len of the lanes that read it (a mixed packed chunk's short lanes do not carry the longest lane's
                extent around the ring). Runtime extents; the scores are unchanged (no lane reads past its kv_len).
            lane_ranges: optional list of ints (default empty = off; bring-up fork, deepseek_v41_flash_d_p PB.7C:
                ONE ring call when a device holds query rows of several segments; needs natural_query_blocks, no
                lane_rows): per device (chip-linear r * TP + c) 41 words [n, (row_lo, row_hi, buffer, start, kv_len)
                x 8]: rows [row_lo, row_hi) of the device's Sq rows (multiples of 32 and of q_chunk_size) score at
                positions start + (row - row_lo) against buffer `buffer`'s keys (0: k / k_local, i: k_extra[i - 1])
                up to kv_len; rows no range covers are not written. Every value (the buffer map too) is a runtime
                value; kv_len must cover every range's. The key multicast is off in this mode.
            keys_gathered: optional bool (default False; bring-up fork, deepseek_v41_flash_d_p PB.KR, needs
                lane_ranges): k already holds every SP shard of the keys each device reads (the caller moved them
                there, e.g. each segment's keys to its own chips only): no all-gather, no arrival wait, the own shard
                read from k too (k_local only fixes the shard geometry), and the all-gather's worker column computes.
                Same scores.
            block_max_compute: optional bool (default False = the writer's block max; bring-up fork,
                deepseek_v41_flash_d_p PB.FBM): with block_keys 32 and block_max_out a STRIP-MAJOR
                [1, 1, Sq / 32 * NB / 8, 256] bf16 ROW_MAJOR tensor (512-byte pages of 8 blocks; NB >= the key tiles,
                a multiple of 8), the compute kernel max-reduces each score tile's rows on the FPU (one block = one
                key tile): the 64 bytes at ((s * NB) + b) * 64 hold the max of query rows 32 s .. 32 s + 31's written
                bf16 scores in keys [32 b, 32 b + 32), for the tiles each call writes; the rest untouched. Exact. No
                block_max_pin / block_bias. ttnn.bringup.ds41.block_max_bf16(strip_major=True) turns it into [Sq, NB].
            qk_transposed: optional bool (default False; bring-up fork, deepseek_v41_flash_d_p IL.1, k_chunk_size 32):
                transposed score tiles S^T = k q^T (q in the FPU's srcA, the keys in srcB), the gates broadcast as
                rows, transposed causal masks, one transpose of each masked score tile before the block max and the
                untilize. The same output contract.
            qk_lofi: optional bool (default False; needs qk_transposed): the qk matmul alone at LoFi (the gate
                multiply keeps the compute config's fidelity). With q bfloat4_b and the keys bfloat8_b the products
                equal HiFi2's (both operands fit LoFi's mantissa bits in this operand order).

        Returns: score [B, 1, Sq, T] bf16 row-major; future/pad columns -inf.
        )doc",
        &ttnn::experimental::bringup::ds41::ring_indexer_score_dsa,
        nb::arg("q"),
        nb::arg("k"),
        nb::arg("weights"),
        nb::arg("k_local"),
        nb::arg("ag_multi_device_global_semaphore"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("topology"),
        nb::arg("num_links") = 1,
        nb::arg("ag_sub_device_id") = nb::none(),
        nb::arg("chunk_start_idx") = nb::none(),
        nb::arg("key_compression_ratio") = 1,
        nb::arg("program_config") = IndexerScoreProgramConfig{},
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("cache_batch_idx") = nb::none(),
        nb::arg("kv_len") = nb::none(),
        nb::arg("seq_subshard_axis") = nb::none(),
        nb::arg("block_cyclic_sp_axis") = nb::none(),
        nb::arg("block_cyclic_chunk_local") = nb::none(),
        nb::arg("block_cyclic_cache_tp_sharded") = false,
        nb::arg("chunk_start_idx_tensor") = nb::none(),
        nb::arg("valid_end_tensor") = nb::none(),
        nb::arg("cache_batch_idx_tensor") = nb::none(),
        nb::arg("index_cache_num_layers") = 1,
        nb::arg("index_cache_layer_idx") = 0,
        nb::arg("natural_query_blocks") = false,
        nb::arg("block_keys") = 0,
        nb::arg("block_bias") = nb::none(),
        nb::arg("block_max_out") = nb::none(),
        nb::arg("block_max_pin") = false,
        nb::arg("natural_query_rows") = 0,
        nb::arg("natural_query_lane_lo") = 0,
        nb::arg("natural_query_lane_hi") = 0,
        nb::arg("lane_rows") = 0,
        nb::arg("lane_starts") = std::vector<uint32_t>{},
        nb::arg("lane_kv_lens") = std::vector<uint32_t>{},
        nb::arg("lane_buffer") = std::vector<uint32_t>{},
        nb::arg("k_extra") = std::vector<ttnn::Tensor>{},
        nb::arg("k_local_extra") = std::vector<ttnn::Tensor>{},
        nb::arg("lane_own_extent") = false,
        nb::arg("lane_ranges") = std::vector<uint32_t>{},
        nb::arg("keys_gathered") = false,
        nb::arg("block_max_compute") = false,
        nb::arg("qk_transposed") = false,
        nb::arg("qk_lofi") = false,
        nb::arg("full_mesh_outer_axis") = 0,
        nb::arg("block_max_output") = nb::none(),
        nb::arg("block_max_from_length") = 0);
}

}  // namespace ttnn::operations::bringup::ds41::indexer_score::detail
