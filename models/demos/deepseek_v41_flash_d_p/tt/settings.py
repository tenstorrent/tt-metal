# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Every switch of deepseek_v41_flash_d_p in one table (core/model_settings.py). Environment variable =
``DS41_<NAME>``. Nothing else in tt/ or bringup/hooks.py reads the environment."""

from __future__ import annotations

from models.demos.common.bringup.core.model_settings import Setting, Settings

TABLE = {
    # ---- which model bringup/hooks.py:device_model returns
    # ---- precision (agent rule 7 / F123 / F137, owner: realistic from the start; every test runs the defaults)
    "MATMUL_FIDELITY": Setting(
        "HiFi2",
        ("HiFi4", "HiFi3", "HiFi2"),
        "the fidelity of the matmuls ATTN_FIDELITY and EXPERTS_PRECISION do not set (mHC hc_fn projection, router "
        "gate, engram wkv; tt/common.py:compute_config). "
        "HiFi2 (P.13, owner rule F123: GLM-5.3's production fidelity) is the default; HiFi4 = the bring-up precision "
        "(a comparison value). P.13, 2x2, chunk 53248-55296, plain profile, HiFi2 alone: device total 220.79 -> 219.52 ms a "
        "chunk (engram_kv 6.02 -> 4.87; mHC hc_fn, router: unchanged); the engram wkv matmul at bfp8 [1024, 6144] x "
        "[6144, 12800]: 2.48 ms HiFi2 (rel 0.0041 vs float64, bias -0.28 %, K-25)",
    ),
    "MM_TUNED256": Setting(
        "on",
        ("packed", "on"),
        "CU.1 (OWNER 2026-12-02): off removed (bringup/REMOVED.md). FIX.45 (overseer, owner Phase 1 plan: configs keyed by chunk size): default on = every 256-rows-a-chip chunk, "
        "single and packed, takes GALAXY256 / GMM256 (P1.2's packed default cost single 8192 +0.6 ms q_a, +0.7..1.0 "
        "attention); packed = the P1.2 path, kept selectable. "
        "P1.2 (OWNER 2026-11-30 Phase 1: the single-request path runs model_bringup's computation): packed = the "
        "GALAXY256 / GMM256 configs on a packed chunk only (tt/page_copy.packed_now, decided per call); a single-request "
        "8192 chunk takes GALAXY / the rule as model_bringup does (it has no 256-row table; GALAXY256's wq_b and wo_a "
        "change the K order: not bit-identical). on = every 8192 chunk (the path before P1.2). "
        "PB.MM256 (OWNER 2026-11-23), read per call (CALL-TIME, bringup/hooks.py batch_call_settings / "
        "batch_call_apply). on = the dense matmuls of an 8192 chunk (256 rows a chip on the 8x4, and the 512 / 1024 "
        "rows some of them pass) take the 8x4 re-sweep's configs (tt/mm_configs.GALAXY256; GMM256 for the grouped "
        "wo_a's knobs): each faster, deterministic and within the accuracy limits; wq_b (minimal) and wo_a (block_w "
        "2) change the fp32 summation order (DS41-390; OWNER rule 3: not a criterion) (results/PB.MM256_ladder.md); "
        "off = the path before (GALAXY / the rule; wo_a "
        "WO_A_GMM_*). A 5120 chunk (160 rows a chip) makes none of these keys: unchanged either way",
    ),
    "FP32_ACC": Setting(
        "needed",
        ("all", "needed"),
        "fp32 accumulation (fp32 DEST) of the model's programs (tt/common.py:fp32_acc; P.13, replaces the boolean "
        "FP32_DEST_ACC): all = every program (the bring-up precision, a comparison value); needed = only the sites that pass "
        "needed=True to tt/common.py:compute_config / attn_compute_config / fp32_acc. Measured P.13 (tt/perf_precision.py, "
        "2x2, per-chip shapes, real weights, bfp8 + HiFi2, random inputs, vs float64): with a 16-bit DEST every dense "
        "projection loses its accuracy, the matmul's reloaded partials biased high (DS41-78): q_a [wq_a | wkv] K 2560 "
        "rel 0.0044 -> 0.034 (bias +2.6 %), wq_b K 1280 0.0041 -> 0.018 (+1.1 %), wo_a K 4096 0.0041 -> 0.056 (+4.5 %), "
        "wo_b K 2048 0.0044 -> 0.026 (+1.8 %), indexer wq_b 0.0041 -> 0.018, indexer weights_proj K 2560 0.0066 -> "
        "0.045, compressor [wkv | wgate] 0.0066 -> 0.045, engram wkv K 6144 0.0041 -> 0.084 (+6.8 %), router gate K "
        "5120 0.0041 -> 0.084 (row 0.12; a top-6 selection); packer L1 accumulation removes the bias but leaves 2-3.5x "
        "the fp32 error (K 1024: 0.0086, K 4096: 0.0144 vs 0.0041). It stays on (needed) at every site: these long "
        "reductions; the stock window sparse_sdpa's softmax statistics (rel vs float64 0.019-0.024 with, 0.026-0.042 "
        "without, worst row 0.064 vs 0.278 at sharp scores); the indexer's ring score (head sum, K-13); the mHC "
        "hc_fn matmul, Sinkhorn, norms and the engram gate sums (fp32 data on the SFPU, DS41-27 / DS41-40); the routed "
        "and shared experts (as GLM-5.3: fp32 DEST gate/up and down). So needed == all today: no program changes (the "
        "matmuls would save 45-55 % without it: e.g. wo_b 0.60 -> 0.28 ms, engram wkv 2.48 -> 1.39 ms a call)",
    ),
    "DENSE_WEIGHTS": Setting(
        "bfp8",
        ("bf16", "bfp8"),
        "the device format of every dense weight the checkpoint stores in fp8 (e4m3 x ue8m0 per 32 x 32; tt/common.py:"
        "dense_dtype): attention wq_a | wkv (tt/q_a.py), wq_b / wo_a / wo_b (tt/attention.py), the indexer's wq_b "
        "(tt/indexer.py), the engram wkv (tt/engram_kv.py); the shared expert is the MoE block's (MOE_BLOCK_SRC). The compressor's wkv / wgate / wk and the indexer's weights_proj are bf16 in "
        "the checkpoint and stay bf16 (rule 7). bf16 = the dequantized values exactly; bfp8 (P.13, "
        "owner rule F123: the checkpoint's own 8-bit width; DeepSeek multiplies them with fp8 kernels) = bfloat8_b, "
        "which keeps 7 magnitude bits under one exponent per 16 values, so an fp8 value more than 3 binades under its "
        "group's largest loses bits: 10-22 % of the values change, ||dW|| / ||W|| 0.0034-0.0051 per matrix (logged at "
        "load, DENSE_BFP8; worst the engram wkv of layer 14, 21.9 % / 0.0051; [N, K] instead of W^T rounds the same "
        "except the engram wkv, 0.0035 vs 0.0045 at layer 1). P.13, 2x2, chunk 53248-55296, plain profile, bfp8 alone: "
        "device total 220.79 -> 220.90 ms (no section moves: these matmuls are compute-bound at 1024 rows a chip); "
        "memory: about half the dense attention / indexer weights (2x2: ~37 MB a layer a chip, + 74 MB an engram layer)",
    ),
    "GEMM_INPUTS": Setting(
        "bfp8",
        ("bfp8", "bf16"),
        "the device format of every dense GEMM input the reference quantizes to fp8 (tt/common.py:gemm_input). OWNER "
        "DECISION 2026-10-28 (F208, realistic precision = whatever the reference uses; FIX.7): the released code's fp8 "
        "act quant-dequant of every fp8 linear's input (reference/ds41_ref.py _q8 / _fp8_linear, lines ~620-630; "
        "docstring 'native', lines ~89-91) and its fp8 q-dq of the attention output before wo_a (line ~889) are the "
        "device's own 8-bit format: the matmul reads bfloat8_b, stored and computed in it (agent rule 17: never a "
        "rounding the device does not compute in). bfp8 (default) = the attention input projection [wq_a | wkv] "
        "(tt/q_a.py, tt/kv.py), wq_b (the softmax scale's multiply writes bfp8), wo_a (its input heads, one typecast "
        "after the head concat), wo_b (wo_a writes bfp8), the indexer's wq_b (tt/indexer.py) and the engram wkv "
        "(tt/engram_kv.py) read bfloat8_b; the routed experts' x / h were bfp8 already (EXPERTS_PRECISION=glm); the shipped block's shared "
        "expert keeps x / h in bf16 (MOE_BLOCK_SRC). Weights, fidelities (ATTN_FIDELITY HiFi2) and fp32 accumulation unchanged. bf16 = the path before FIX.7 (bf16 matmul "
        "inputs; the shared expert's as before FIX.9)",
    ),
    "ATTN_FIDELITY": Setting(
        "HiFi2",
        ("HiFi4", "HiFi2"),
        "the attention-side matmuls' fidelity (tt/common.py:attn_compute_config; P.7, owner comparison 2026-10-18 of "
        "Marko Staletovic's GLM-5.3 attn_fidelity HiFi2): the attention input projection [wq_a | wkv] (tt/q_a.py), "
        "wq_b, the window / compressed sparse_sdpa programs, wo_a, wo_b (tt/attention.py), the indexer's weights_proj / "
        "wq_b and ring score (tt/indexer.py), the compressor's [wkv | wgate] and wk (tt/compressor.py). mHC, norms, "
        "router, experts, shared expert keep MATMUL_FIDELITY; fp32 DEST per FP32_ACC. HiFi4 = the "
        "bring-up precision; HiFi2 (the default, P.7) = GLM-5.3's (HiFi2 matmuls read ~0.28 % low, K-25)",
    ),
    "FP32_WEIGHT_ROUND": Setting(
        "srca",
        ("srca", "rne", "truncate"),
        "fp32 matmul weights the FPU reads as matmul in1 (mHC hc_fn, tt/common.fpu_weight), rounded to nearest-even "
        "at load so what the FPU multiplies is exact and the error unbiased. srca = to the 9 explicit mantissa bits "
        "HiFi4 multiplies of in1 (srcA; in0 / srcB keeps TF32's 10), FIX.4 / DS41-42; rne = to TF32 (the device then "
        "truncates the 10th bit: mixes bias -3.46e-4); truncate = uploaded as fp32 and truncated by the FPU (K-30, "
        "DS41-31). Load time only, no per-chunk cost. Measured FIX.4 attempt 5 (golden inputs, 2x2, L0 attn / L0 ffn / "
        "L1 attn / L1 ffn / L2 attn; Sinkhorn sfpu_fp32): device mixes vs fp64 rne 3.4e-4..3.9e-4 (bias -2.8e-4.."
        "-3.4e-4), srca 7.5e-5..1.5e-4 (bias +1.9e-5..+6.6e-5); step vs the CPU step rne 6.1e-5 / 1.1e-4 / 1.4e-4 / "
        "1.5e-4 / 1.0e-4, srca 1.1e-5 / 4.4e-5 / 6.0e-5 / 6.6e-5 / 5.9e-5 (limits 3.5e-5 / 1.5e-4 / 3.9e-4 / 2.8e-4 / "
        "4.1e-4). Either rounding leaves a fixed per-column error (host alone: worst column bias tf32 9e-5..1.7e-3, "
        "srca 1.9e-4..1.8e-3 of rms) that only an exact fp32 weight (a split matmul, owner: no) removes",
    ),
    # ---- attention (tt/attention.py)
    "STATIC_TABLES": Setting(
        "off",
        ("on", "off"),
        "OWNER DECISION 2026-11-18 (FIX.38): default off, P.74's A/B: off at 1M +11.8 ms wall / +10 %, accuracy and "
        "determinism identical; the per-user replicated table removed (2.5 GiB a user a chip at 1M; off holds shared "
        "gather buffers instead, one per gathered source with HISTORY_GATHER_HIDE=on); item 4 of the slot-state page "
        "solved. off runs with HISTORY_GATHER=rows and the persistent buffers (P.74) and HISTORY_GATHER_HIDE=on (P.75). "
        "on stays the alternative. "
        "P.21 (owner comparison 2026-10-22, fusion report item 3): the sparse-attention table of the compressed layers. "
        "on = ONE persistent table per KV source and slot (tt/compressor.AttnTable, allocated with the source's served "
        "compressed cache): [compressed history in natural order (group j at row j), max_seq / r rows | window region "
        "(128 carry + S chunk rows)] bf16 ROW_MAJOR, replicated; the compressor appends the chunk's rows with ONE "
        "ttnn.experimental.slice_write (and a host load of the served cache writes the same rows), each compressed "
        "layer slice_writes its [carry | chunk] window rows into the region (the layers of one source run in order "
        "and reuse it), and the index list is [load-time window ids + the region's base | the top-k ids as they are]: "
        "mesh_partition + concat (+ the compaction gather for starts < 128). No per-chunk gather / concat of the "
        "history, no top-k -> table-row remap; the table's shape is the same in every chunk. off (the default) = no "
        "table: the history gathered over the mesh per chunk (HISTORY_GATHER; P.19, P.74), [window | history], the remap. Data "
        "moves only (the same bf16 rows and the same keys per query): not a precision switch. Memory: a replicated "
        "copy of each source's compressed KV per slot (2x2 at 57,344: r2 28 MiB, r1 56 MiB a chip)",
    ),
    "HISTORY_GATHER": Setting(
        "rows",
        ("rows", "rows_axes", "tiles"),
        "P.74 (owner 2026-11-18; only with STATIC_TABLES=off; P.73's HISTORY_GATHER_OVERLAP renamed to what it is): "
        "how a KV source's compressed history is gathered over the mesh each chunk (tt/sparse_attention._compressed). "
        "rows = ONE stock high_bw_all_gather straight from the served cache's slab (input_batch_index) into a "
        "persistent buffer allocated with the compressed caches and shared by every chunk, user and source of its "
        "size (tt/history_gather.py): only each chip's first nb chunk periods move (gathered_dim_size), every owner "
        "at a fixed slot of the slab's rows, over the whole mesh (cluster_axis=None) for the TP-dedup cache; no slice "
        "copy, no TP / SP intermediate, no allocation per chunk. rows_axes = P.73's row gather (the slab's rows "
        "sliced, high_bw_all_gather over TP then SP as ROW_MAJOR rows, each output allocated per chunk; 8x4, a "
        "source at 1M: 10.04 -> 5.93 ms vs tiles). tiles = the P.19 / P.72 path (the rows tiled, all_gather TP then "
        "SP, untilized; at an odd chunk count the TP gather takes the composite all_gather). All three put the same "
        "bf16 rows under the same keys (the table rows differ only in where an owner's rows sit): bit-identical",
    ),
    "HISTORY_GATHER_HIDE": Setting(
        "on",
        ("on", "off"),
        "P.75 (owner 2026-11-18; only with STATIC_TABLES=off, HISTORY_GATHER=rows): where a KV source's history "
        "gather runs. on = the history [0, c S) of every source gathered in the model's mode (c = start / S, complete "
        "before the chunk) is gathered at the first engram layer's wait for its host rows (the device idles there, "
        "P.73), each source into a persistent buffer of its own (tt/history_gather.py; shared by every user); at the "
        "source's layer only the chunk's own periods (1 or 2 an owner) are sliced, gathered into a small persistent "
        "buffer and slice_written into the same fixed-stride rows (bit-identical table, index and sdpa). Memory: one "
        "buffer per gathered source instead of one per size. off = P.74 (the whole [0, nb S) gathered at the source's "
        "layer into the buffer shared by every source of a size)",
    ),
    "HOST_HIDE_THREADS": Setting(
        24,
        None,
        "P.78, HOST_HIDE=on: numba threads of every engram layer's hash and gather + tiling (layer 1's job is the one "
        "the device waits for). Host bench (16 GB table, 5120 rows x 24 slots): 8 / 16 / 24 / 32 threads 4.0 / 1.8 / "
        "1.5 / 1.7 ms; in the model (95 GB table) 24 threads 3.4-4.0 ms. Layer 14's job at 8 vs 24 threads: chunk "
        "wall 96.0 vs 93.5 ms (median of 14, 142k). The Galaxy host has 64 logical CPUs. EH.1 re-sweep (8192 "
        "chunks, C++ host path, ENGRAM_GLUED_ONECALL / ENGRAM_SINGLE_PIECES on; median of 14, wall ms 24 / 32 / 48): "
        "single 139264 95.5 / 97.0 / 95.6, 4x2k 139264 103.0 / 103.6 / 103.2, single 1024000 120.3 / 120.3 / 121.7, "
        "4x2k 1024000 130.8 / 132.1 / 132.0: 24 kept (the CPU bench's 32-thread gain does not reach the model)",
    ),
    "ENGRAM_SINGLE_PIECES": Setting(
        "on",
        ("on", "off"),
        "EH.1 (OWNER 2026-11-28, HP.2 lever 4), read per chunk. on = a single-request chunk's TP-sharded engram rows "
        "(HOST_HIDE=on, resident table) go up in TtEngramRows.upload_pieces(single=True) uploads, each below "
        "tt-metal's 32 MiB pinned-write threshold (non-blocking), as the glued path (PACKED_HOST_FAST); off = one "
        "upload (53.5 MB at 8192 rows: the pinned, BLOCKING write that waits for the device's backlog under the "
        "command queue's lock, DS41-332). The pieces are concatenated on the device in take_engram_rows (one "
        "ttnn.concat a layer); the same bytes (tests/perf/test_engram_onecall.py). EH.1, 8x4, single 8192, in-model "
        "A/B (7 alternating rounds): L14's upload 13.7 -> 1.8 ms (139264) / 15.8 -> 1.9 (1024000), wall 98.27 -> "
        "96.09 / 120.47 -> 119.72 ms; packed chunks unchanged (results/EH.1_engram.md). Default on",
    ),
    "HOST_HIDE_DEFER": Setting(
        3,
        None,
        "P.78, HOST_HIDE=on: the later engram layers' jobs are submitted after the main thread launched the first "
        "engram layer + this many layers (layer 4 with layer 1 first): past the source layer 2 (10.7 ms of host), "
        "where the host starts to lead the device. Sweep at 142k (median of 14): 1 / 3 / 5 / 7 -> 94.4 / 93.5 / 94.2 "
        "/ 94.9 ms (within noise)",
    ),
    "COMPRESS_KV_SERVED": Setting(
        "bfp4_rows",
        ("bf16", "bfp4_rows"),
        "The served compress_kv caches 1_compress_kv_r2 / 3_compress_kv_r1 (the rows decode reads, tt/runners/"
        "kv_contract.py). OWNER DECISION 2026-12-21 (PW.1): 4-bit by default, decode moves to 4-bit with prefill. "
        "bfp4_rows = the 320 B bfloat4_b row records (the layout of the attention table / history records: [32 "
        "exponents | the same 32 | 256 nibble bytes]), uint8 [.., rows / r, 320] ROW_MAJOR, the record a decoder's "
        "split BFP4 cache stores byte for byte (tt-blaze DSV41_BFP4_KV=1; the KV chunk table then moves 16 x 320 / "
        "32 x 320 B records): each chip encodes its own compressor rows once (ttnn.bringup.ds41.ckv_bfp4, "
        "tt/compressor.own_records) and every served write (aligned, follow-up, replay rotation, packed lanes) moves "
        "those records as rows (ttnn.bringup.ds41.embedding index_stride over uint8 rows, no encode in the write); the "
        "history gather moves the served records as they are (no pack a chunk), a host load encodes the rows once, a "
        "host read decodes them. bf16 = bf16 rows (the path before: under HISTORY_FORMAT=bfp4 every chunk packs them "
        "into records for its gather, so the served rows are a second, 16-bit copy of what attention reads; a "
        "decoder that reads bf16). bfp4_rows needs HISTORY_FORMAT=bfp4 (STATIC_TABLES=off) or CKV_FORMAT=bfp4_rows "
        "(STATIC_TABLES=on): attention reads records either way",
    ),
    "COMPRESSOR_FUSED": Setting(
        "on",
        ("off", "on"),
        "KC.1 (OWNER 2026-12-21: the fused KV compressor op behind this switch; OWNER 2026-12-22: the default is on, "
        "the measured A/B vs the stock compressor (both sides COMPRESS_KV_SERVED=bfp4_rows) is a net win). on = the KV sources' "
        "(layers 2, 8, 14 ratio 2, 20 ratio 1) compressed-KV branch through the native op "
        "ttnn.operations.ds41_kv_compressor (NP.1's C++ port of branch ds41_kv_compressor_fused @ f5bc86643e3; one "
        "program: pair pool (ratio 2) -> bf16 RNE -> RMSNorm -> bf16 latent -> exact RoPE on the last 64 -> bf16 -> "
        "320 B bfloat4_b row records); its records replace PW.1's encode (own_records) on every served write "
        "(aligned, follow-up, replay, packed lanes). The op takes one valid for the mesh: where a chip's keep "
        "differs (a padded last chunk, a replay's rotated rows) the projection rows p of the dropped groups are "
        "zeroed before the op (zero rows -> zero latent -> zero records, the bytes the stock mask + encode give); "
        "packed lanes move the op's records through MK.1's keep (record_rows), nothing masked before the op. The index-key branch reads the op's bf16 latent. REQUIRES COMPRESS_KV_SERVED=bfp4_rows "
        "and STATIC_TABLES=off (the model refuses to build without them) and a chip's rows in the op's set {256, "
        "512, 640, 1024} (8x4 at 2048 / 4096 / 5120 / 8192-token chunks). The smaller boxes' chunks (galaxy_4x4, "
        "loudbox_2x4, quietbox_2x2: 1280 / 2560 rows a chip, outside the op's set) need COMPRESSOR_FUSED=off: the model "
        "raises at build, no fallback. off = the stock compressor, unchanged",
    ),
    "HISTORY_FORMAT": Setting(
        "bfp4",
        ("bf16", "bfp4"),
        "P.77 (OWNER DECISION 2026-11-18: everything optimized from now on is on a 4-bit compressed-KV path, as the "
        "reference: fp4 e2m1 + e4m3 per 16, ds41_ref.py:78; only with STATIC_TABLES=off, HISTORY_GATHER=rows): the "
        "format of the compressed history sparse attention reads. bfp4 = every chip packs ITS OWN served bf16 rows into "
        "320 B bfloat4_b row records (slice + tilize + ttnn.bringup.ds41.ckv_bfp4, SFPU round to nearest even) into a local "
        "record buffer BEFORE the gather (P.11's pack-before-gather), every chunk from the served rows (no private "
        "copy: right whoever wrote the slot); the whole-mesh high_bw_all_gather moves the records (320 instead of 1024 B "
        "a row) into the persistent history buffers (3.2x smaller), read by the sdpa fork's ROW_BFP4 + kv_window (the "
        "bf16 window region). The chunk's own rows (P.75's tail) packed the same way before their tail gather. Under "
        "COMPRESS_KV_SERVED=bfp4_rows (the default since PW.1) the served cache holds those records and the gather "
        "moves them as they are (no pack). bf16 = the P.74 / P.75 bf16 history (BF16 + kv_window)",
    ),
    # ---- routed experts (tt/experts.py)
    "EXPERTS_IMPL": Setting(
        "bfp4_mse",
        ("bfp8", "bfp4", "bfp4_mse"),
        "FIX.22 (owner 2026-11-04: bfp4_mse is the shipped default; P.28's A/B rung last err_final_hidden 0.140 vs "
        "0.190 for bfp4, same bytes, device +1.9 ms / wall -1.0 ms at 51200, within noise). P.27 (owner 2026-11-02, "
        "A/B by P.27 / P.28 / P.29; P.27 had committed bfp8, P.28 set it back to bfp4): bfp8 / bfp4_mse on "
        "MOE_IMPL=block too (the block takes the laid-out op in its dtype). bfp4_mse = bfloat4_b with each 16-value "
        "group's shared exponent (along K, inside one ue8m0 block) chosen on the host at load by least squared error "
        "between the group's largest exponent and one below (the large values saturate at 7; ties: the largest), handed "
        "to ttnn as values bfloat4_b packs losslessly (asserted at load; tests/test_experts_bfp4_mse.py); bfp8_down4 "
        "(w2 alone bfloat4_b) was removed in CU.1 (it failed at load: no block weight format). Each value has its own expert cache names; tt/experts.py:expert_weight_round "
        "is the CPU emulation per value. "
        "The routed experts' weight format (tt/experts.py): every expert's w1 / w3 / w2 laid out ONCE at load in the "
        "flat op's bank layout from the stored [N, K] matrices (weights_nk; no per-chunk weight work). bfp8 = "
        "bfloat8_b, exact for every e2m1 x e8m0 value along K (asserted at load; W^T would round 48 of the run's 2304 "
        "matrices, DS41-35); bfp4 (owner pick 2026-10-17, P.1: memory for galaxy_4x4; the default P.10 to FIX.22, agent "
        "rule 7 / F117: the checkpoint's own fp4 width) = bfloat4_b, lossy (3 magnitude bits under the group's "
        "exponent, round to nearest even; changes 16.4-16.6 % of the fp4 values per layer, worst matrix ||dW|| / ||W|| "
        "0.118-0.124, logged at load), 0.5625 B per value: 0.44 GiB per layer per chip (17.8 GiB at 40 layers on 4x4, "
        "8.9 on 8x4; bfp8 33.6 / 16.8). P.10 on the shipped path (flat + weighted combine, bf16 sums, glm precision): "
        "the flat plan keeps its cores (48 gate/up, 32 down, 10 free cells, 9 accumulators, one pass) with mt 1 -> 2 "
        "and a 1156 -> 948 KB flat arena; synced experts call, 2x2, chunk 2048, random inputs "
        "(tt/perf_experts.py::test_weights_bfp4): 4.47 -> 3.47 ms at layers 0 and 24; vs float64 with the exact fp4 "
        "weights bfp8 rel 0.0202 / 0.0206, bfp4 0.184 / 0.205 (bias +0.037 / +0.040), bfp4 vs float64 with "
        "bfp4-rounded weights 0.0202 (the device path as exact as bfp8's; the rest is bfloat4_b's rounding of the "
        "weights, DS41-74). FIX.9 deleted the per-chunk fp4_decode value and the loop / unified kernels (EXPERTS_KERNEL)",
    ),
    "EXPERTS_WEIGHT_CACHE": Setting(
        "on",
        ("on", "off"),
        "FIX.4 (overseer): the routed experts' laid-out weights (the flat op's bank layout, EXPERTS_IMPL's block "
        "format) cached on disk by FlatRoutedExpert(cache_prefix=) under the run's tt_cache "
        "(<art>/tt_cache/<mesh>[-scaled]/<version>/experts-<revision>/, tt/experts.py:expert_cache_prefix: keyed by "
        "the layer's stored expert tensors, the layer and EXPERTS_IMPL; the fork's file names add the dtype and the "
        "layout's hash), with a completion marker that also keeps bfp4_stats. A hit skips the host dequant, checks "
        "and packing. One on-disk layout (owner 2026-11-06): the fork's bank-major files (<stem>.bm.bin, "
        "bank_major.py; a hit = the layer's .bm.bin files, a miss writes only those); an old .tensorbin-only cache is "
        "never read: convert it (tools/convert_expert_cache.py, host only). The run's tt_cache is the node-local "
        "mirror of the shared master paths.tt_cache_shared (F261, core/weight_cache.py: pulled at run start, pushed "
        "after a build). off = build from the checkpoint every time (the miss path, no files). 8x4 layer 0, bfp4: see "
        "BREADCRUMBS FIX.4 for miss / hit times; 7.6 GB of disk per layer (bfp4), 13.6 GB (bfp8)",
    ),
    "EXPERTS_PRECISION": Setting(
        "glm",
        ("glm",),
        "the routed experts' own precision (the MoE block runs glm only, owner decision D8 2026-10-27; full, the flat "
        "op's MATMUL_FIDELITY variant, went with the flat path in CL.1): glm (P.4, owner comparison 2026-10-18) = Marko Staletovic's flat "
        "expert as GLM-5.3 runs it (glm53_flash_d_p/tt/experts_ag.py): the expert matmuls at LoFi, x and h tiles bfp8 "
        "(x_bf16 = h_bf16 = False), y bfp8 TILE (y_bf16 = False; combine reads bfp8 TILE), fp32 DEST in gate/up and "
        "down (down_fp32 = True, GLM_AG_DOWN_FP32's default). Combined with EXPERTS_IMPL=bfp4 for GLM's weight format. "
        "P.4, 2x2, chunk 53248-55296, plain profile, flat: experts 128.9 (glm + bfp4) vs 149.2 ms (full + bfp8) per "
        "chunk (the deleted separate-combine chain); ladder last (glm + bfp4) worst layer L03 0.99524, state min 0.99710; "
        "layer-0 experts vs CPU rel 0.131, bias +3.4 % (DS41-64)",
    ),
    "FFN_NORM_DTYPE": Setting(
        "bf16",
        ("fp32", "bf16"),
        "P.8 (owner comparison 2026-10-19): the dtype ffn_norm writes (tt/norm.py, gather=True): fp32 = today's; bf16 = "
        "the normalized row rounded once to bf16 by the last multiply's packer, so the row all-gather moves half the "
        "bytes; the router (bf16 x @ bf16 gate) and the experts / shared expert read it as is (no conversion op)",
    ),
    "COMBINE_SPLIT": Setting(
        "on",
        ("on", "off"),
        "FIX.23 (DS41-235, P.50): the combine's order-free sum, named in the determinism gate's metric "
        "(tests/test_determinism.py). The shipped block (Marko's MoE block, tt/moe_block_v2_adapter.py) does not read it: its combine's int32 "
        "snap (q 2^-15, order-free to 65536) replaced it; the main block that read it was deleted in CL.1 (OWNER "
        "2026-12-01)",
    ),
    "MOE_BLOCK_SPLIT_ROWS": Setting(
        "on",
        ("off", "on"),
        "MOE_BLOCK_SRC=block only (owner 2026-11-18: a smaller fabric packet against the intermittent device hangs; "
        "Marko's MOE_BLOCK_SPLIT_ROWS=1, tt-metal#64573). on = the mesh opens with a fabric payload of 6208 B "
        "(tt/moe_block_v2_adapter.fabric_payload): below a 10240 B token row + its 32 B trailer, so the block's dispatch "
        "and combine send each row as two packets (the ops read the payload the mesh opened with; since MO.1 main's #68418 "
        "code: rows at any payload). off = 10880 B, a row a packet",
    ),
    "MOE_DOWN_BANKS": Setting(
        "rotate",
        ("rotate", "nearest"),
        "P1.7 (overseer OV-96, 2026-12-01): MOE_BLOCK_SRC=block, the routed experts' down weights in DRAM "
        "(ttnn.bringup.ds41.moe_block FlatLayoutOptions.down_banks_nearest). rotate = core d's block k in bank (d + k) % 8, "
        "the layout before main #67450 (every cached .moe_blk file is laid out so). nearest = main #67450's: each "
        "down core's blocks on its nearest bank(s) (fewer NOC0 hops a block; values identical) - a new weight layout, "
        "so every layer's cache is rebuilt (~2.7 min and ~7.6 GB a layer): owner decision",
    ),
    "EXPERT_X_PIECES": Setting(
        "min8k",
        ("legacy", "min8k"),
        "P.59 (owner 2026-11-14; re-measured on the rebased block by P1.7: -15 / -11 / -10 % of the flat op at "
        "256 / 512 / 1024 tokens an expert, bit-identical): the flat routed expert's x snake "
        "cut-through pieces (ttnn.bringup.ds41.moe_block FlatLayoutOptions.x_min_piece_bytes, "
        "flat_routed_expert_program_factory.cpp). legacy = the source's choice (4 pieces whenever the x block splits "
        "into 4 16-byte-aligned pieces; 64-row sub-blocks: 4 x 4352 B). min8k = Marko Staletovic's 1e2ab798da1 "
        "(x-pieces hunk only): the most of 4 / 2 / 1 pieces of at least 8 KB each (64-row sub-blocks: 2 x 8704 B; "
        "128-row: still 4). Same math, only the forwarding granularity: outputs bit-identical. His one-chip "
        "benchmark (12 experts x M tokens): M 256 946 -> 744 us, 2048 6034 -> 5026; M 64 unchanged. Since MO.1 (main "
        "#67451: x moved a row pass's rows at a time, one piece a row tile) both values pick 1 piece of 8704 B at this "
        "model's shapes: a no-op (flat op within 0.08 %, bit-identical)",
    ),
    # ---- mHC (tt/mhc.py, tt/residual.py)
    "POST_COLLAPSE": Setting(
        "on",
        ("on", "off"),
        "P.34 (owner 2026-11-06, mHC study opportunity #1; needs MHC_FUSED=on, BF16_ACTIVATIONS=on, OWN_ROWS=on, "
        "HC_SINKHORN=sfpu_fp32). on = a residual whose mhc_post already emits the next hc step's row (attn_residual "
        "for ffn_hc, ffn_residual for the next layer's attn_hc, the engram add for its layer's attn_hc) also writes that "
        "step's inputs in the same pass (fork option mhc_post collapse_pre): y = sum_k pre_k X'_k of the bf16 X' it "
        "just wrote (pre = the residual's own mixes columns 0..3, DS41-3) and, on each row's root after the partials' "
        "sum, the step's hc (DeepSeek's coefficients + Sinkhorn); the hc step then runs no mhc_pre (one program "
        "and a 4 x H stream re-read fewer a call). Bit-identical to off (the same SFPU code and bf16 rounding points). "
        "Layer 0's attn_hc and the hc steps after a layer the model does not run keep their mhc_pre. off = the "
        "P.23 path (mhc_post stats row + mhc_pre(collapse_pre=) a hc step)",
    ),
    "NORM_IN_MHC": Setting(
        "on",
        ("on", "off"),
        "P.35 (owner 2026-11-06, mHC study opportunity #3; needs POST_COLLAPSE's conditions and bf16 attn_norm / "
        "ffn_norm outputs on whole rows). on = a residual pass that writes the next hc step's collapsed y "
        "(POST_COLLAPSE) writes the RMS norm of it instead (fork option mhc_post norm_weight: the sum of y^2 an exact "
        "fp32 SFPU sum in a spare column of the partial rows, rsqrt on each row's root, (y rsqrt) w on the SFPU, one "
        "bf16 rounding); attn_norm / ffn_norm then run no rms_norm (80 programs a chunk fewer). Not bit-identical to "
        "off: the rms_norm fork's statistic is FPU-grade (TF32 reads, a -1.6e-4 row-scale bias, README Limits), this "
        "one exact, so some outputs differ by one bf16 step (fork test: 1e-5 of the elements one step off float64). "
        "Layer 0's attn_hc and any hc step that keeps mhc_pre keep their rms_norm. off = the P.34 path",
    ),
    "WOA_BANK_SHAPE": Setting(
        "band",
        ("band", "row", "rect"),
        "WA.3, WOA_BANK=on: the cores of each DRAM bank (bank.plan shape). band = a WOA_BANK_CORES / 2 x 2 rectangle "
        "on the bank's anchor side in the 2-row band nearest its anchor (WA.2's best); rect = today's interleaved "
        "path's core set (one 8 x WOA_BANK_CORES rectangle from (0, 0), grid row g = bank g; OV-79: 147.7 us at 256 rows "
        "and 121.2 at 160 vs band's 130.3 / 114.2, today 151.1 / 131.7: not within noise of band); row = one grid row a "
        "bank on its anchor side. Inside the matmul-capped grid (max_grid, 11 x 10 on a Galaxy)",
    ),
    "WOA_BANK_CORES": Setting(
        10,
        None,
        "WA.3, WOA_BANK=on: cores a DRAM bank (bank.plan cores_per_bank; 8 banks x 10 = 80 matmul cores <= "
        "MAX_WORKER_CORES). WA.2 sweep: band 10 beat band 12 (124.1 vs 128.8 us at 256 rows), 8 no better, 6 far worse",
    ),
    "WQB_BANK": Setting(
        "on",
        ("off", "on"),
        "QB.1 (OWNER 2026-11-27, plan step 4: wq_b on the per-bank C++ grouped_matmul, G = 1; FIX.42's op probe, "
        "tests/woa/test_qbob_bank_probe.py, DS41-405), read per call (CALL-TIME, bringup/hooks.py batch_call_settings "
        "/ batch_call_apply). on = the attention's wq_b (ATTN_SP32_PROJ: [rows, 1280] @ [1280, 32768] bfp8 -> bf16, "
        "replicated) runs ttnn.bringup.ds41.grouped_matmul with a G = 1 bank layout (ds41/host/gmm_bank.py: the 1024 "
        "column tiles split evenly over the 8 DRAM banks, each bank's columns over 11 cores next to it, K-major in its "
        "own bank, x multicast in each cluster; GMM_N_SUB DEST sub-blocks), layout and knobs by the load's rows a chip "
        "(tt/mm_configs.WQB_BANK_KNOBS: 256 rows rect 11 bw 4 depth 4, 160 rows row 11 bw 4 depth 3). Op level (8x4, "
        "the matmul-capped 11 x 10 grid): 238.8 -> 202.9 us a call at 256 rows, 195.6 -> 151.4 at 160; rel vs fp64 "
        "equal to the stock call's; NOT bit-identical to it (another K order, DS41-390: judged by the reference gate, "
        "repeats exact). off = today's interleaved weight through mm_configs (minimal / 1D). A layout this load did not "
        "upload (WQB_BANK_COPIES) raises, never a fallback. Default off until the owner accepts (brief)",
    ),
    "WO_A_GMM_BLOCK_W": Setting(
        4,
        (1, 2, 4, 8, 16, 32),
        "P.81, ATTN_ROOFLINE: K tiles a block of ttnn.bringup.ds41.grouped_matmul at the attention's wo_a. Op probe (8x4): "
        "bw 4 0.133, 8 0.140, 16 0.144, 32 0.150 ms (depth 4; bit-identical: one fp32 sum either way)",
    ),
    "WO_A_GMM_DEPTH": Setting(
        4,
        None,
        "P.81, ATTN_ROOFLINE: K blocks of x and of the weight buffered a core (grouped_matmul depth). 2 and 4 within "
        "0.001 ms at bw 8 on the 8x4",
    ),
    "FFN_FEED": Setting(
        "on",
        ("on", "off"),
        "P.36 (owner 2026-11-06, mHC study opportunity #2; needs NORM_IN_MHC's conditions, OWN_ROWS "
        "and a mesh with >= 2 chips over TP). on = the attn_residual pass that writes ffn_norm's "
        "output (mhc_post collapse_pre + norm_weight) also writes the MoE head's input (the column split [S/SP, H/TP]) "
        "on every chip of the TP group: the own column block locally, the others over the fabric from port cores "
        "(fork option mhc_post feed_output: one port per direction and link in the grid cap's last cores, a ready "
        "fence and an arrival count on two global semaphores made at load, tt/ffn_feed.py); the MoE layer then runs no "
        "all_to_all_async_generic (40 a chunk fewer). Bit-identical to off (the same bf16 values, moved). off = the P.35 "
        "path (a TP all-to-all in the MoE layer)",
    ),
    "FFN_FEED_LINKS": Setting(
        2,
        None,
        "P.36: fabric links per direction of FFN_FEED's port cores (2 ports a link: 4 cores of the 110-core cap at 2; "
        "the all-to-all it replaces used num_links=2)",
    ),
    "HBAG_SEND_NOC": Setting(
        "noc0",
        ("noc1", "noc0"),
        "NB.1 (OWNER 2026-12-03): the NoC that ttnn.bringup.ds41.high_bw_all_gather's senders and local-copy writers "
        "use on the gather-hide sub-device (calls with sub_core_grids: column 11 on the Galaxy, tt/gather_hide.Split); "
        "the readers take the other NoC and the link workers are placed by hops on the senders' NoC (fork option "
        "send_noc). noc1 = the stock op (send / write NoC1, read NoC0); noc0 = send / write NoC0, read NoC1 (from a "
        "column of ports NoC0 sends fan out along their rows instead of funnelling up column 11). Every other call "
        "(the serial gathers on the full grid) keeps noc1. Bit-identical (data moves on another route). Read per call "
        "(tt/ccl.hbag; a held model takes the run's value through hooks.batch_call_apply)",
    ),
    "SINGLE_IDS_READBACK": Setting(
        "once",
        ("once", "per_row"),
        "PF.3 (OWNER 2026-12-03, PK.1 fix 7): how the single serving entry (tt/runners/adapter._host_ids) reads the "
        "chunk's ids back from the engine's input before the engram job. once = mesh column 0's SP rows enqueued back "
        "to back with ONE wait (the last read blocks; the queue completes them in order), as packed_device."
        "ids_from_input under PACKED_HOST_FAST=on; per_row = one blocking to_torch per SP row (PK.1: 2.0-3.7 ms before "
        "the engram job starts). The same ids either way (host-only). Read per call (a held model takes the run's "
        "value through hooks.batch_call_apply)",
    ),
    "PACKED_SEG_WRITES": Setting(
        "multi",
        ("multi", "per_segment"),
        "PF.4 (OWNER 2026-12-03, PK.1 fix 4): a packed chunk's per-segment served writes and history packs. multi = "
        "one fork call per cache role and layer for every segment (ttnn.bringup.ds41.update_padded_kv_cache_targets: "
        "each segment's slot / start / valid / input rows as runtime args, no per-segment slice or metadata pick; "
        "history_gather's owned packs as one ttnn.bringup.ds41.ckv_bfp4_rows_targets a group); per_segment = one "
        "update_padded_kv_cache (and its slice / scalar picks) and one ckv_bfp4_rows per segment (PK.1: 8 / 6 calls a "
        "segment, ~25-50 us of host each). The same bytes either way. Read per call (a held model takes the run's "
        "value through hooks.batch_call_apply)",
    ),
    "PACKED_GLUE_BATCH": Setting(
        "multi",
        ("multi", "per_segment"),
        "GP.2 (OWNER-delegated, PK.2 fix 6): a glued packed chunk's per-segment calls PF.4 left. multi = every "
        "segment's index-key decodes of one prefetch or indexer layer in ONE ttnn.bringup.ds41.unpack_fp8_rows_targets "
        "(tt/index_keys.batched: each segment's rows, batch and lane buffer as runtime args), and the compressor's "
        "served fp8 encode of every segment in one stock cast outside a gather-hide region (tt/packed_glued._glued_write: "
        "the stock per_token_cast_to_fp8 loops several 32-row blocks a core on the whole grid; inside a region the "
        "groups stay at the region's cores); per_segment = one decode a segment and source, encode groups of "
        "cast_core_limit // blocks segments (PK.2: 6 decodes a segment, 1-4 extra encode groups at 4-8 segments). The "
        "same bytes either way. Read per call (a held model takes the run's value through hooks.batch_call_apply)",
    ),
    "PACKED_SNAPSHOT_SEND": Setting(
        "once",
        ("once", "per_segment"),
        "SN.1 (OWNER-delegated perf, PK.1 fix 3), read per call (CALL-TIME: a held model takes the run's value through "
        "hooks.batch_call_apply): the served window snapshot write after each layer (tt/snapshot_send.py). once = "
        "ttnn.bringup.ds41.layer_send's kind SNAP_ONCE: every segment's 128-row snapshot of the layer in one call, each "
        "32-row block multicast ONCE by the chip that owns it over the 2D fabric (N / S trunks with E / W teeth, the E / "
        "W half-rows; 4 port cores a chip x every link of a direction, rows striped over the links) straight into "
        "every chip's slab, no relay; one program for any segment count (the count, slots and blocks are runtime "
        "values); a single-request chunk takes the same kind with one item. per_segment = the path before (PB.9G "
        "SnapshotSend.multi / one dyn send a segment: a relay tree a block, store-and-forward a hop, link 0 only). The "
        "same slab bytes on every chip either way",
    ),
    "PACKED_REGION_PREP": Setting(
        "ahead",
        ("ahead", "inline"),
        "RS.1 (OWNER 2026-12-04 perf, PK.2 fix 5 + OV-121), read per call (CALL-TIME: a held model takes the run's "
        "value through hooks.batch_call_apply): the host work of a packed chunk's gather-hide region switches "
        "(tt/gather_hide.py, the short plan, PB.3H). ahead = the first source's gather plan and the first region's "
        "history packs made when the chunk begins (gather_hide.Hide.__init__, inside begin_packed, before layer 0 is "
        "queued), and the owned sends' program key cached per held buffer (tt/owned_gather._geom_fast: the geometry "
        "string read once per buffer, every entry checked by shape / dtype / layout); inline = today: the plan and "
        "packs at each region, every owned send building its key from str(memory_config()) of every buffer. The same "
        "programs, row ranges and bytes either way",
    ),
    "SDPA_KV_STAGING": Setting(
        "on",
        ("on", "off"),
        "SP.2 (OWNER 2026-12-14): the sparse_sdpa fork's ROW_BFP4 records ride main's KV staging (#67925 / #68547): "
        "main's sampler, planner and cost model decide per call which 1024-row blocks of the compressed history are "
        "copied into the free L1 of the op's cores, and picks inside them are read from there (fork option "
        "kv_staging). on = main's plan decides (it may stage nothing); off = no staging, the record gathers of SP.1 "
        "(every pick from DRAM). The same bytes either way (bit-identical attention). Read per call "
        "(tt/packed_onecall.sdpa_lanes, tt/attention.TtSparseAttention._sdpa)",
    ),
    "SDPA_HIST_READ": Setting(
        "history",
        ("history", "capacity"),
        "PF.2 (OWNER 2026-12-03, PK.1 fix 6): the owner stride of the gathered compressed-history buffers "
        "(tt/history_gather.py, HISTORY_GATHER=rows) that sparse_sdpa reads its top-k rows from. capacity = today's "
        "layout: owner q's rows at q R (R = the slab's rows: the slot capacity / owners, 16384 at 1M on the 8x4), a "
        "power-of-two stride whose 32 short owner bands at short history alias onto the same DRAM banks (layer 2 at "
        "51,200: 0.70 ms a call vs 0.57 with compact rows, tests/perf/test_pf2_sdpa_capacity.py). history = owner q at "
        "q (R + OWNER_SKEW) (256 rows: 0.557 ms), every buffer allocated once with that room (+owners x 256 rows). The "
        "same rows and ids either way (bit-identical attention). Read per call (every writer and reader of a buffer "
        "takes its stride from tt/history_gather.stride; a held model takes the run's value through "
        "hooks.batch_call_apply)",
    ),
    "FFN_FEED_PORTS": Setting(
        "beyond",
        ("beyond", "grid"),
        "PM.1 (OWNER 2026-12-03): where FFN_FEED's 2 x FFN_FEED_LINKS port cores (fabric reader / sender, no matmul) "
        "sit. beyond = the device grid's first column past the matmul cap (column 11 on the Galaxy, bottom up; fork "
        "option mhc_post feed_ports_beyond), so the attn_residual pass's merge / norm units split over all 110 "
        "matmul-grid cores; the feed's global semaphores cover the whole grid (tt/ffn_feed.py). grid = the ports in the "
        "cap's last column (PB.8), the units over the other cores. Where the grid has no column past the cap (no cap, "
        "or inside a gather-hide region) beyond = grid. Bit-identical (data moves). Read per call",
    ),
    "MHC_POST_TAIL": Setting(
        "v2",
        ("v2", "v1"),
        "MP.2 (OWNER 2026-12-05, 'try it'): the residual passes' mhc_post tail (fork option tail_v2; tt/mhc.py "
        "collapse_kwargs, read per call, so one load serves both values). v2 = each column's y collapse in the mix's "
        "DEST window (the packer's bf16 rounding of X' done on the SFPU), the units over the cores in reverse grid order "
        "(the last blocks on the cores whose reads land last, DS41-509), each partial in its root's L1 and summed in "
        "block order as it lands, the rstd sent as the units' tile, the root's hc transposes after the rstd; the roots "
        "on free cores past the matmul cap (fork option roots_beyond, no matmul) outside a gather-hide region. v1 = PM.1's "
        "program. Bit-identical (every sum keeps its order)",
    ),
    "TP_SUM_BLOCKS": Setting(
        "cols",
        ("cols", "rows"),
        "how tt/ccl.py:tp_sum (the replicated TP sums: q_a / wkv exchange, mHC mixes, compressor, indexer and engram "
        "partials) splits its fabric reduce-scatter. cols (K.1 contract, DS41-128): column blocks (dim 3) + a column "
        "gather; when the width does not split into 32 x TP columns, the fixed-order gather_add. The add order then "
        "depends on the column only, so a position's sum is the same whatever row of the chunk it lands on (the "
        "serving contract: layer 0's window KV rewritten by the pulled-back chunk with the same bytes). rows: the old "
        "row blocks (dim 2) + row gather: on TP > 2 each row block adds the TP partials in another ring order, so a "
        "position's bf16 sum depends on the chunk's start (1 ulp on whole tiles). Same volume either way",
    ),
    # ---- engram host path (2x2 session, bringup/ENGRAM_HOST_PATH.md; ENGRAM_TABLE / _GATHER_THREADS: rows bit-identical)
    "ENGRAM_TABLE": Setting(
        "resident",
        ("mmap", "resident"),
        "where tt/engram.py reads the engram tables (layers 1, 14; 94.5 GiB each, 8-bit). mmap = the checkpoint "
        "mapping with MADV_RANDOM over the table's bytes (one 4 KB page a row; owner 2026-11-06: the read-ahead mapping, "
        "each random 256-byte row faulting in up to read_ahead_kb, is gone, and 'random' is this mode's old name); "
        "resident = the 8-bit bytes copied into anonymous memory "
        "once at build (ENGRAM_HUGEPAGES, ENGRAM_BUILD) (~189 GiB of host RAM for both layers). QB 2x2 host (503 GB RAM, 990 EVO Plus "
        "NVMe, read_ahead_kb 128, 32 CPUs), layer 1, 5120 tokens, gather a layer a chunk: cold read-ahead mapping "
        "7.2 s, cold mmap (MADV_RANDOM) 0.42 s (8 threads), resident 9-15 ms; load of one layer resident 109 s. With ENGRAM_ROWS=bfp8 resident "
        "holds the rows already as bfloat8_b (272 B a row, 104.4 GB a layer; built in 84 s at 1.24 GB/s) and a 5120-token "
        "chunk takes 7.6 ms on 8 threads from hash to TILE bytes. Default resident (owner 2026-10-28; random before). "
        "Tests: mmap (owner 2026-10-28: no table build at every test's start; rows bit-identical, "
        "tests/test_engram_table_modes.py); a timed gate sets DS41_ENGRAM_TABLE=resident (X.3, owner 2026-11-06)",
        test="mmap",
    ),
    "ENGRAM_BUILD": Setting(
        "background",
        ("background", "load"),
        "FIX.10: when ENGRAM_TABLE=resident builds its tables. background = on one thread started when the model's "
        "engram layers are created (before the decoder layers load), so the ~74 s build (2 x 104 GB read at ~2.7 GB/s and "
        "packed by numba, nogil) overlaps the weight load; the first chunk's begin_chunk waits for whatever is left. "
        "load = in the constructor, blocking (the path before FIX.10). Same bytes either way",
    ),
    "ENGRAM_GATHER_THREADS": Setting(
        8,
        None,
        "Python threads the engram row gather is split over (torch indexing releases the GIL). QB: cold random 1 / 8 "
        "/ 32 threads 1265 / 424 / 484 ms; mmap hot 1 / 8 threads 10 / 19 ms; resident 1 / 8 threads 11-15 / 9-13 ms "
        "(torch intra-op 16 / 8 threads). Default 8: the cold gather (owner 2026-10-28); also the bfp8 pack's threads",
    ),
    "CKV_FORMAT": Setting(
        "bf16",
        ("bf16", "bfp4_rows"),
        "P.38 (OWNER 2026-11-06, PD migration first cut: decode's cache formats still open, both KV caches 16-bit end to "
        "end for now; the owner returns to 4-bit later): default bf16, above the reference's fp4 (owner's call, "
        "temporary); with WINDOW_KV_FORMAT=bf16_tiles the table is the bf16 history alone (tt/compressor.history_only), "
        "read by the sdpa fork as BF16 + kv_window (fork option KV_WINDOW, the per-chip bf16 window region beside it). "
        "Before P.38: "
        "the compressed KV attention table (tt/compressor.AttnTable, read by sparse_sdpa; needs STATIC_TABLES=on). OWNER "
        "DECISION 2026-10-28 (F208, FIX.8; developed on the 2x2; default bfp4_rows after the 2x2 ladder, owner: a win): "
        "the reference stores the compressed KV in 4 bits (fp4 e2m1 + e4m3 per 16, ds41_ref.py:797-799). bfp4_rows = the "
        "history as bfloat4_b row records, 320 B a row ([32 exponents | the same 32 | 256 nibble bytes]), written by the "
        "packer (ttnn.bringup.ds41.ckv_bfp4: SFPU round to nearest even, byte-equal to the host packer; the packer alone "
        "truncates bfp4 in effect) and read by the sparse_sdpa fork's kv_format ROW_BFP4 through the unpacker (no "
        "data-movement RISC byte work), the window region a separate bf16 tensor (index list not compacted). The served "
        "records stay bf16 rows holding the rounded values (contract and tt-d-gen unchanged; a host load re-encodes "
        "them exactly). 2x2 rung last (55296, chunk 2048, 8 layers): device 61.56 -> 61.79 ms per chunk (+0.4 %), "
        "sparse_sdpa 0.93-0.95 ms both; ladder err vs golden: compress_kv 0.004-0.039 -> 0.111-0.118 (limits "
        "0.19-0.21), layers within limits (worst L20 0.032 / 0.051, L24 0.029 / 0.042); table 3.3x smaller. "
        "bf16 = bf16 rows, stock sparse_sdpa",
    ),
    "WINDOW_KV_FORMAT": Setting(
        "bf16_tiles",
        ("bf16", "bfp8_blocks", "bfp8_tiles", "bf16_tiles"),
        "the window KV sparse_sdpa reads. P.38 (OWNER 2026-11-06, PD migration first cut: both KV caches 16-bit for now, "
        "the owner returns to 8 / 4 bits later): default bf16_tiles, computed and read in bf16 with no rounding step, "
        "above the reference's e4m3 (owner's call, temporary); works with CKV_FORMAT=bf16 (the sdpa fork's BF16 + "
        "kv_window) and bfp4_rows (ROW_BFP4 + bf16 kv_window); where a chip owns < 128 rows (the decoder tail, P.31) it "
        "runs as bf16 (replicated bf16 rows; compressed layers read them as kv_window, WindowTables.window_rows). "
        "Old default: bfp8_tiles (with CKV_FORMAT=bfp4_rows). (DS41-150, OWNER DECISION 2026-10-29 13:00; developed on "
        "the 2x2): the reference "
        "stores it as e4m3 with a power-of-two scale per 32 (ds41_ref.py _window_kv). bfp8_blocks = the [carry 128 | "
        "chunk S] window region as bfloat8_b blocks of 32 consecutive rows a page (ttnn.bringup.ds41.ckv_bfp4 dtype=bfloat8_b "
        "blocks=True: SFPU round to nearest even), read by the sdpa fork as kv_window (compressed layers, CKV_FORMAT="
        "bfp4_rows) or kv_format ROW_BFP8 (window-only layers), two NoC reads a block: 3-4x closer to native than the "
        "reference's e4m3 (lowbit_derisk/LOWBIT_PHASE1.md), sparse_sdpa -4 % compressed / -17 % window-only layers on one "
        "card. The served 0_window_kv cache stays bf16 (contract unchanged; temporary, owner 2026-10-29 13:25). bf16 = "
        "the bf16 row table (the path before). bfp8_tiles (P.18, owner 2026-10-30 A12, the default; needs CKV_FORMAT="
        "bfp4_rows, STATIC_TABLES=on and more than one chip): each chip's OWN window region, [carry 128 | its q_rows "
        "query rows] (8x4: 288 rows, 9 tile rows), per layer, as bfloat8_b tile rows (the same 32-row pages, 16-value "
        "exponent groups and nearest-even rounding as bfp8_blocks: the same values): the chip rounds only its own rows "
        "(ttnn.bringup.ds41.ckv_bfp4 into region rows 128..), the carry (the previous chip's last 128 rows) comes by ONE "
        "neighbour send over the fabric in sequence order (tt/window_send.py; the last chip sends its kept tail of the "
        "previous chunk to chip 0) instead of the window all-gathers, and sparse_sdpa reads each query's 128 rows from "
        "the region by load-time per-chip index lists (a band of consecutive rows, two NoC reads a block). The served "
        "0_window_kv copy is unchanged (its TP gather and write). bfp8_blocks = the replicated [128 carry | S] blocks "
        "(the path before P.18). bf16_tiles (P.26, OWNER 2026-11-01: 8 vs 16 bits, a switch only, ready should it be needed; "
        "never the default: the shipped window KV stays 8-bit, bfp8_tiles, as the reference's e4m3 (FIX.20 restored "
        "the default after P.26 had made bf16_tiles it for the A/B)): bfp8_tiles' per-chip region, neighbour send and index lists, "
        "but the region kept in bfloat16 with no rounding step: [1, 1, 128 + q_rows, 512] bf16 ROW_MAJOR a layer (8x4: "
        "288 rows, 294912 B a layer, 11.80 MB for 40 layers vs 166464 B / 6.66 MB in bfp8_tiles; kept tail 128 KiB vs "
        "74 KB a layer a slot), the chip's own rows untilized + slice_written at row 128, the carry sent as 128 row "
        "pages (tt/window_send.py), read by sparse_sdpa as bf16 rows (window-only layers: stock sparse_sdpa BF16; "
        "compressed layers: the fork's ROW_BFP4 kv_window bf16 rows), above the reference's e4m3 (comparison only)",
    ),
    "INDEX_K_FORMAT": Setting(
        "bfp8",
        ("bf16", "bfp4", "bfp8"),
        "the index keys the indexer scores (DS41-150, OWNER DECISION 2026-10-29 13:00): the reference stores them as "
        "fp4 e2m1 with a power-of-two scale per 32 (ds41_ref.py _compressor). bfp4 = the tiled key slab rounded to "
        "bfloat4_b (ttnn.bringup.ds41.bfp_round, nearest even) and the ring's key buffer bfloat4_b (ring_indexer_score "
        "reads them through the unpacker): top-512 selection error 7.6-15.7 % vs the reference's own fp4 8.0-16.6 % "
        "(CPU, native goldens), 3.6x less ring traffic. The served index-key cache stays bf16. bf16 = the path before. "
        "bfp8 (P.40, owner A/B 2026-11-07; the default stays bfp4 until the owner decides): the same slab rounded to "
        "bfloat8_b instead (ttnn.bringup.ds41.bfp_round, nearest even) and the ring's key buffer bfloat8_b, read by "
        "ring_indexer_score through the unpacker as bfp4 is; the query keeps INDEX_Q_FORMAT. The served keys "
        "(INDEX_K_SERVED) are untouched in every arm",
    ),
    "INDEX_K_SERVED": Setting(
        "fp8_row192",
        ("fp8_row192", "bf16"),
        "P.39 (OWNER 2026-11-06, PD migration first cut, compatibility with Blaze decode for now): the served index-key "
        "caches 2_index_k_r2 / 4_index_k_r1. fp8_row192 = Blaze decode's indexer key cache rows byte for byte: uint8 "
        "[.., 192] ROW_MAJOR a compressed position, bytes 0..127 e4m3 of key / scale, 128..131 the fp32 scale "
        "(clamp(amax, 1e-4, 3e38) / 448), 132..191 zero; encoded on the device by the stock "
        "ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8 (round_scale_to_power_of_two=False) + "
        "ttnn.bringup.ds41.pack_fp8_rows (zeroed pad rows stay all zero), and served also under the re-index layers that "
        "read the ratio-1 source's keys (24 / 28 / 32 / 36: Blaze's REINDEX caches hold layer 20's key, "
        "csa_attention/op.py:1126-1161); the indexer scores the private copy INDEX_K_COPY picks (P.41: bfp8, the "
        "served rows then encoded from it; bf16 = tt/compressor.TtServedRows' slab of the old path, not served). "
        "Records 32 / r x 192 B. bf16 = the path "
        "before (bf16 rows of 128, 256 B, served on the KV sources only)",
    ),
    "INDEX_K_COPY": Setting(
        "bfp8",
        ("bfp8", "bf16"),
        "P.41 (OWNER 2026-11-07): the index keys' private copy each KV source keeps for its indexers "
        "(tt/compressor.TtServedRows). bfp8 = ONE persistent bfloat8_b TILE copy [1, 1, rows / r, 128] a chip (no 16-bit "
        "copy): each chunk's new keys rounded once to it (ttnn.bringup.ds41.bfp_round, nearest even) and written in place "
        "(start % chunk == 0: at the chip's tile row; any other 32-aligned start: the two W blocks the chunk touches "
        "read back exactly, the rows written by update_padded_kv_cache, re-rounded in place, an identity on the old "
        "rows); the indexer scores that copy as it is (no per-chunk tilize / re-rounding of the history), and the "
        "served Blaze 192-byte rows are encoded (stock per_token_cast_to_fp8 + pack_fp8_rows) from the chunk's bf16 keys "
        "or the bfp8 keys, as INDEX_K_SERVED_FROM picks (P.44). Needs INDEX_K_FORMAT=bfp8 and INDEX_K_SERVED=fp8_row192: with any "
        "other value of either it FALLS BACK to the bf16 copy (logged once). bf16 = the path before P.41: a persistent "
        "bf16 copy (the served rows encoded from it), tiled and rounded to INDEX_K_FORMAT by the indexer every chunk",
    ),
    "INDEX_K_SERVED_FROM": Setting(
        "bf16",
        ("bf16", "bfp8"),
        "P.44 (OWNER 2026-11-10): with INDEX_K_COPY=bfp8, which keys the served Blaze 192-byte index rows (and the "
        "re-index mirrors') are encoded from (tt/compressor.TtServedRows._put8). bf16 = the chunk's tiled bf16 keys "
        "(the bfp_round input), the stock per_token_cast_to_fp8 of the bf16 key, as Blaze decode's own writer "
        "(DsaIndexerDirectKCacheUpdate) and the path before P.41; the tiled copy is a per-chunk transient. bfp8 = P.41's "
        "path: the bfp8 copy k8 typecast to bf16, then encoded (fp8(bfp8(key))). The scored bfp8 copy is the same "
        "either way. No effect under INDEX_K_COPY=bf16 (served rows from the bf16 copy)",
    ),
    "INDEX_K_SOURCE": Setting(
        "served",
        ("served", "private"),
        "P.76 (OWNER 2026-11-18, item 3 of the slot-state page): what the prefill indexer scores. served = ONLY the "
        "served state: Blaze decode's 192-byte index rows (INDEX_K_SERVED=fp8_row192) of [0, the chunk's end) decoded "
        "each chunk (ttnn.bringup.ds41.unpack_fp8_rows: e4m3 x scale, nearest even onto bfloat8_b) into a persistent "
        "bfloat8_b buffer per KV source (tt/index_keys.py, shared by every user/slot; no per-user copy), which the "
        "ring score reads as before; the history [0, c S) is decoded at the chunk's first engram wait (as P.75's "
        "history gather), the chunk's own W blocks at the indexer. Correct whatever wrote the slot's history (a store "
        "load, a d2p pull, a reused slot). The keys scored are bfp8(fp8(key)). Needs INDEX_K_SERVED=fp8_row192 and "
        "INDEX_K_FORMAT=bfp8 (else falls back to private). private = the path before P.76: the private copy "
        "INDEX_K_COPY picks (P.41 k8), written by this process only",
    ),
    "INDEX_Q_FORMAT": Setting(
        "bfp4",
        ("bf16", "bfp4"),
        "the index query (DS41-150, OWNER DECISION 2026-10-29 13:00): the reference quantizes it to fp4 e2m1 with a "
        "power-of-two scale per 32 after its RoPE (ds41_ref.py _indexer). bfp4 = the roped bf16 query rounded to "
        "bfloat4_b (ttnn.bringup.ds41.bfp_round, nearest even) before the score. bf16 = the path before",
    ),
    "INDEX_TOPK_OP": Setting(
        "fork",
        ("fork", "stock"),
        "the indexers' top-k op (DS41-151, owner 2026-10-29: a fork, the stock op untouched): fork = "
        "ttnn.bringup.ds41.topk_large_indices, upstream's split LLK (#62035 / #62488 / #62411) plus the K' 512 port of the "
        "split segmented body, in the fork with its own LLK copy (index top-k 512 over 27648 keys 596 -> 337 us, over "
        "262144 2258 -> 954 us on one p150b; candidate k 2048 182 -> 138 us). stock = "
        "ttnn.experimental.topk_large_indices (the path before)",
    ),
    "INDEXER_QCHUNK256": Setting(
        "128",
        ("128", "64"),
        "IQ.1 (overseer 2026-12-06, IZ.1 fix 1; DS41-519): the ring indexer score's q chunk where a chip holds 256 "
        "query rows (the packed / 8192-token chunk on the 8x4), plain indexer layers (TtIndexer.QCHUNK256; the "
        "candidate source and the re-index layers take it with INDEXER_QK_LOFI_ALL=on only, IL.2: on their HiFi2 score "
        "the candidate source measured slower at 1M), read per call (call-time, bringup/hooks.py "
        "batch_call_settings; one load serves both). 128 = 2 query groups x 5 row blocks = all 110 score cores (the "
        "single path's TtIndexer.score_cfg and the glued paths' configs; the dynamic glued call's lane ranges end on "
        "whole q chunks: a segment's last range is extended over the pad rows of its last q chunk, computed with the "
        "segment's geometry and never kept). 64 = the path before: the cap of 64 (DS41-117) on the single / static "
        "glued path, q chunk 32 on the dynamic glued call (88 cores). Bit-identical (each score is one row's products "
        "and head sum in the same order on any q chunk). Other row counts keep the cap of 64",
    ),
    "INDEXER_QK_LOFI": Setting(
        "on",
        ("on", "off"),
        "IL.1 (overseer 2026-12-06, IZ.1 fix 2; owner: scores bit-identical to the HiFi2 path at LoFi speed): the plain "
        "indexers' ring score (TtIndexer only) as transposed score tiles S^T = k q^T: q (bfp4) in the FPU's "
        "srcA, the keys (bfp8) in srcB, so the qk matmul runs LoFi with every product exact (K-30), the gate multiply "
        "at ATTN_FIDELITY (fork options qk_transposed + qk_lofi of ttnn.bringup.ds41.ring_indexer_score), relu(q.k) "
        "staged fp32: scores and block maxes bit-identical to off (op probe at 131072 / 1024000: 0 bytes differ). "
        "off = the HiFi2 path (ATTN_FIDELITY, q in srcB; tt/common.attn_compute_config). Read per call (call-time, "
        "bringup/hooks.py batch_call_settings)",
    ),
    "INDEXER_QK_LOFI_ALL": Setting(
        "on",
        ("on", "off"),
        "IL.2 (OWNER 2026-12-07): IL.1's transposed exact-LoFi ring score (qk_transposed + qk_lofi) for the other two "
        "indexer kinds: the candidate source (layer 20, TtCandidateIndexer: the writer's 8-key fp32 block max with the "
        "own-block pin) and the re-index layers 24-36 (TtReindexer: the writer's block bias), with q chunk 128 at 256 "
        "rows a chip (INDEXER_QCHUNK256's cap; off keeps 32 / 64). The transposed tile is "
        "transposed back to a bf16 [q, k] tile before the untilize, so the writer epilogues read the same strip: "
        "scores, block maxes and the candidate pool bit-identical to off (op probe at 131072 / 1024000: 0 bytes differ; "
        "a call -8..-14 % candidate, -16..-21 % re-index). Under DECODER_SKIP=decode (serving) these layers never run "
        "in prefill: the change reaches DECODER_SKIP off / exact runs only. off = the HiFi2 path (ATTN_FIDELITY, q in "
        "srcB) for those kinds. The plain indexers follow INDEXER_QK_LOFI. Read per call (call-time, bringup/hooks.py "
        "batch_call_settings)",
    ),
    "INDEXER_BLOCK_SELECT": Setting(
        "on",
        ("on", "off"),
        "PB.BM (OWNER 2026-11-21), read per call (CALL-TIME, listed in bringup/hooks.py batch_call_settings and "
        "refreshed in batch_call_apply). The plain indexers' top-512 (enc_source layers: TtIndexer; not the candidate "
        "source, whose block maxes are pinned, nor the re-index layers, whose scores are biased) by EXACT block-max "
        "pre-selection: the score op also writes each query's max over every 32 keys (main's block_max_output, bf16), "
        "the top-512 blocks by max, "
        "then the top-512 of their keys (one two-level topk_large_indices, INDEXER_BLOCK_TOPK). The top-512 keys always lie in the top-512 blocks by max, so the selected SET is "
        "the plain top-k's up to ties at the 512th value (which the plain op leaves undefined too); the order of tied "
        "keys may differ. Taken when the chunk's key count is >= INDEXER_BLOCK_SELECT_MIN (a host decision on the "
        "length; both paths' programs depend on shapes only and runtime.compile warms both). off = the plain "
        "top-k over every visible key (the path before)",
    ),
    "INDEXER_BLOCK_TOPK": Setting(
        "two_level",
        ("two_level",),
        "IX.4 / MW.1 / TK.1 (OWNER 2026-12-15: one mechanism, main's): how the block path (INDEXER_BLOCK_SELECT) "
        "selects from the score op's block maxima (main's #68623 block_max_output, [Sq, T / 32] bf16; MW.1: its writer "
        "sends a run of entries a write, byte-identical). two_level = main's two-level topk_large_indices (one op, "
        "block_max_tensor); TK.1: the fork's narrow selection for k <= 512 (512 blocks, 16384 candidates sorted at K' "
        "512). Exact (the same SET as the plain top-k up to ties at the 512th value). Op probe, 8x4, sync wall a call, "
        "the block top-k (tests/perf/test_mw1_probe.py, results/TK.1_report.md): 131k 0.24 ms, 1M 0.44 ms; the PB.BM "
        "chain it replaced (top-512 blocks, block_gather, top-512, block_keys; removed by TK.1) 0.52 / 0.65. Load-time",
    ),
    "INDEXER_BLOCK_SELECT_MIN": Setting(
        "auto",
        None,
        "PB.BM / PB.FBM (INDEXER_BLOCK_SELECT=on): the smallest key count (the scores' kv_len: compressed keys, "
        "positions / ratio) at which a single-request indexer call takes the block path; below it the plain top-k. "
        "auto (P1.2, OWNER 2026-11-30 Phase 1: model_bringup's single-request computation) = 262144 either way "
        "(model_bringup MB.8: the 8x4 5120 chunk's wall crossover; tt/indexer.py BSEL_MIN_AUTO). Before P1.2 auto was "
        "this branch's own crossover (set the number for that path): INDEXER_BMAX_COMPUTE=on 163840 "
        "(PB.FBM, 8x4 ladder single 8192, block - plain steady device / wall ms: 135168 keys +0.6 / +1.0 (resumed -1.1 "
        "/ -1.5), 200704 keys -2.4 / -0.8, 266240 keys -2.7 / -2.1, 516096 keys -7.0 / -9.9; 73728 keys -0.2 / +1.9); "
        "off 131072 (PB.BM: the writer's block max, crossover ~111k keys). A number: that threshold on both. Call-time",
    ),
    "INDEXER_BLOCK_SELECT_MIN_PACKED": Setting(
        "auto",
        None,
        "PB.BM / PB.FBM (INDEXER_BLOCK_SELECT=on): the same threshold for the glued packed path's one-call ring "
        "(lane_ranges; the chunk's largest key count). auto: INDEXER_BMAX_COMPUTE=on 196608 (PB.FBM, 8x4 ladder "
        "chip-aligned 4 x 2k, block - plain steady device / wall ms: 73728 keys +0.4 / +1.3, 135168 keys -1.2 / +2.2 "
        "(resumed -1.1 / +2.4), 200704 keys -1.5 / -2.1 (resumed -2.3 / 0.0), 266240 keys -2.1 / -2.1, 516096 keys "
        "-5.6 / -8.4: the extra launches cost wall below ~200k keys); off never (PB.BM: the writer-core block max cost "
        "the ranges ring +1.3 ms a layer at 139264, +2.6 at 1M). A number: that threshold on both. Call-time",
    ),
    "LOWBIT_HOST": Setting(
        "on",
        ("on", "off"),
        "P.12 (galaxy 8x4, owner 2026-10-29 19:00: the host time of FIX.14's low-bit writes, DS41-142): on = the window "
        "blocks' carry and chunk rows in ONE ttnn.bringup.ds41.ckv_bfp4 call a layer (fork option prefix: [carry | chunk] "
        "at row0 0; tt/attention._put_blocks) and that call and ttnn.bringup.ds41.bfp_round (tt/indexer.py, index query and "
        "keys) as the fork's compact programs (option compact: merged core ranges, every runtime arg common, the "
        "kernels split the work by core index, row0 frozen in the program), bfp_round into each layer's persistent "
        "output buffers (no allocation a call). 8x4 isolated host a call (tt/perf_lowbit_host.py): window blocks "
        "160 + 60 -> 58 us a layer, bfp_round 207-213 -> 60 us. Same records and values (the blocks' unwritten gap "
        "bytes aside, DS41-144). off = FIX.14's path (two calls a layer, per-core runtime args, a new bfp_round "
        "output a call)",
    ),
    "INDEXER_TOPK_LOCAL": Setting(
        "on",
        ("on", "off"),
        "P.8 (galaxy 8x4, owner decision 2026-10-29, option C of the SP=32 study): on = the all-device model's indexer "
        "top-k stays on the chip that scored it ([1, 1, Sq, K] uint32, the chip's own query rows; tt/indexer.py "
        "TtIndexer.local): no all_gather over TP after topk_large_indices and no mesh_partition back to the chip's "
        "rows in the sparse attention's index list (tt/sparse_attention.py _index / _index_static), as DeepSeek-V3's "
        "sparse MLA when attention is not head-sharded; the state read-back concatenates the chips' rows "
        "(tt/model.py _ids_to_host). off = the top-k gathered over TP to [1, 1, S/SP, K] and partitioned again by "
        "the attention (the path before P.8). Same ids, same bytes",
    ),
    "CKV_PACK_BEFORE_GATHER": Setting(
        "on",
        ("on", "off"),
        "P.11 (galaxy 8x4, owner 2026-10-29 13:35; CKV_FORMAT=bfp4_rows, and WINDOW_KV_FORMAT=bfp8_blocks for the "
        "window): on = each chip rounds + packs ITS OWN rows (the SP row's block) with ttnn.bringup.ds41.ckv_bfp4 (compact, "
        "prepared) into a load-time local record buffer, writes its served rows locally (compressed KV: the rounded "
        "values; window: the bf16 rows, as before), and the all_gather over SP moves the packed records (compressed "
        "KV 320 B a row, window bfloat8_b blocks 578 B a row, vs 1024 B bf16), which are slice_written into the "
        "attention table / window blocks; the window carry is the previous chunk's last 4 blocks (kept per layer) or "
        "the served rows packed. Taken at chunk-aligned starts (start % chunk == 0: the server's order is then each SP "
        "row's own block); other starts run the off path. Same table bytes (records are per row; the window blocks' "
        "unwritten gap bytes aside, DS41-144). off = the bf16 rows gathered over SP, then every chip packs all of them "
        "(the path before P.11)",
    ),
    "HOST_ALLOC": Setting(
        "on",
        ("on", "off"),
        "P.15 (galaxy 8x4, owner 2026-10-30; DS41-171: the chunk is host-bound, 372 buffer allocations a warm chunk). "
        "on = fewer per-chunk allocations, outputs bit-identical: (1) the in-step fabric all_gathers (mHC row exchange, "
        "split-norm stats, the attention window kv over TP: 160 a chunk on 8x4) write persistent outputs allocated AT "
        "LOAD TIME (tt/ccl.py reserve / site=; never mid-forward, DS41-146), ccl.dealloc skipping them; (2) the block "
        "MoE: the exchange's arena probe (arena_fits) is the arena its call then uses (one L1 allocation a layer "
        "instead of two), and the fused tail writes a load-time output; (3) the attention's fixed-shape intermediates "
        "(q_a's bfloat8_b input and projection, wq_b's input and output, wo_a's input and output) and the window "
        "carry's two slices write load-time outputs (output_tensor / optional_output_tensor), one per site for every "
        "layer (tt/host_alloc.py). off = today's path",
    ),
    "FORK_OUT_BUFFERS": Setting(
        "on",
        ("on", "off"),
        "P.16 (galaxy 8x4, owner 2026-10-30; DS41-171 / DS41-172: ~500 bring-up fork calls a chunk each allocate their "
        "output, ~35 us of host a call). on = the forks ttnn.bringup.ds41.rms_norm, mhc_pre, mhc_post (stats variant) "
        "and rotary_embedding_indexed write load-time outputs (fork options output_tensor / hc_output / y_output / "
        "stats_output / stats_scratch) at every call site whose output is read and dropped inside its layer: attn_norm, "
        "q_norm, kv_norm, ffn_norm (stats and output), attn_hc (hc and y), ffn_hc (y), attn_residual's stats row, both "
        "residuals' partials scratch, the kv / q / output RoPE. Outputs kept across layers or chunks keep allocating: the "
        "mHC streams, ffn_hc's hc (the next layer's pending pre), ffn_residual's stats row (the next layer's), the "
        "final norm, the compressor / indexer sites. Buffers allocated at load time (tt/host_alloc.reserve_forks), one "
        "per site for every layer; outputs bit-identical. off = today's path (the ops allocate)",
    ),
    "STEADY_STATE": Setting(
        "on",
        ("on", "off"),
        "FIX.16 (owner 2026-10-31, framework F236): what the device model's steady_state(start) does before each TIMED "
        "profile / wall run (never before an accuracy run). on = every layer's window carry is marked as the kept tail "
        "of a whole previous chunk ending at start (tt/attention.TtWindowCache.steady), so the timed run takes the "
        "consecutive-chunk path serving takes (no carry rebuild from the served cache: slice + to_layout + ckv_bfp4 a "
        "layer); the carry's values are the last run's tail (timing only). off = no-op: every timed run rebuilds the "
        "carry (the path before FIX.16; comparison only)",
    ),
    "DECODER_SKIP": Setting(
        "off",
        ("off", "exact", "replay128", "decode", "fill"),
        "P.30 (owner 2026-11-03, the Causal Encoder-Decoder's decoder skip, arXiv 2609.19969; default off until the "
        "owner decides). off = every layer on every chunk (the caller's ``last`` is ignored). exact = on a chunk the "
        "caller marks not the request's last (TtDS41Model.begin_chunk(tokens, start, last=False)) layers 0-19 run in "
        "full and layer 20 (the candidate / KV source) only its KV projection (attn_hc, attn_collapse, attn_norm, "
        "compressor: the compressed KV and index keys layers 20-39 read); layer 20's attention / MoE and layers 21-39 "
        "are skipped (their window caches note the positions as missing). On the last chunk (last=True, or None: not told) "
        "every layer runs; a decoder layer whose window rows before the chunk were skipped masks them (the window "
        "index lists of position 0: never reads them). Exact for rows >= chunk start + 20 x 127. replay128 = P.31 (owner "
        "2026-11-03, DeepSeek-V4.1-Flash's SWA Bounded Replay, n_win 128; approximate by design): the same skip on "
        "chunks marked not last; the chunk marked last (last=True) runs the decoder only on its tail, as a chunk of its "
        "own on the decoder tail model (TtDS41Model.build_tail: tail_chunk = 32 SP TP rows, the rows on mesh row 0), "
        "every window truncated to the tail; a request on a cached prefix starts replay_rows (128) before its new "
        "tokens, begin_chunk(.., replay=True): every layer's window truncated at that start. Where the request's last "
        "chunk starts and where replay128's tail starts: SKIP_TAIL_START (the caller asks TtDS41Model.last_start(end)). "
        "last=None (not told: the harness, the engine) runs every layer in both values. "
        "decode = P.51 (OWNER 2026-11-12, decode's proposal, Kartik Paigwar: prefill never runs layers 21-39; decode "
        "runs [P, N) through all 40 layers itself, P = (N - 128) // KV_BLOCK_SIZE x KV_BLOCK_SIZE): the serving runtime "
        "(tt/runners/adapter.py) marks every chunk not-last, so layers 0-19 run in full, layer 20 only its KV / index "
        "head (kv_only: the compressed KV and index keys) and layers 21-39 never; every layer is still acked. Per "
        "position p of a chunk with the engine's global_write_start g (begin_chunk(.., write_start=g)): p < g is an "
        "encoder replay (layers 0-19, every window truncated at the chunk's start, DeepSeek's Encoder SWA Bounded "
        "Replay; no history-cache row below g is written: compressed KV, index keys, layer 20's caches; layer 20's KV "
        "head does not run on a chunk wholly below g); p >= g as today. Layers 0-19's window snapshot is written on "
        "every chunk; layers 20-39's never (decode recomputes their windows). The model's own callers (the ladder, "
        "the profile: last unset) run every layer, as off; BRINGUP_CHUNK_LAST=0 times the skipped chunk. "
        "fill = every layer on every chunk, as off, and a global_write_start above the chunk's start is an encoder "
        "replay of every layer, as decode's: every layer's window snapshot is served, so decode replays nothing below "
        "the cut",
    ),
    "WINDOW_KV_KEEP": Setting(
        "snapshot128",
        ("snapshot128",),
        "P.42 (OWNER 2026-11-07, decode's review; the only value since CU.1, which removed P.32's full / ring / none: "
        "bringup/REMOVED.md; the switch stays for the frozen contract helper tests/bringup/contract/caches.py that reads "
        "it). The model keeps the last 192 window rows a slot and layer as a ring (slot = position mod 192; "
        "tt/attention.WindowRing) for its own attention (every position up to the prompt's end attends normally), and "
        "serves a 128-row snapshot per slot and layer (all layers) as 0_window_kv, tensor_type snapshot: position p at "
        "row p % 128, written only for p < cap = actual_end // KV_BLOCK_SIZE x KV_BLOCK_SIZE (P.49, DS41-219: decode's "
        "cap; decode receives [0, cap) of the history caches and replays [cap, prompt_len)); rows of no position < cap "
        "(a prompt shorter than 128 + 64) are zero. bf16 ROW_MAJOR 512 wide, 32-row records in one DRAM bank (4 records "
        "of 32 KiB a layer), the same bytes on every chip (one device group). Rewritten from the ring after the layer's "
        "window write on every chunk the caller does not mark not-last (begin_chunk last=False skips it; tt-d-gen's "
        "chunk header has no last flag, so the serving runtime writes it on every chunk and the snapshot is final at the "
        "last chunk's acks). A start whose carry is not kept (another request's prefix, a resume older than the ring, a "
        "pulled-back chunk) has its window truncated there (TtWindowCache.truncate, start class 0) under "
        "DECODER_SKIP=exact / replay128 and is refused (ValueError) under DECODER_SKIP=off. Under DECODER_SKIP=exact / "
        "replay128 every layer's snapshot is written on the request's last chunk when SKIP_TAIL_START=cap (P.43; the "
        "decoder layers replay128 runs on its tail model from the tail's own window rows, the model's internal none "
        "keep: one working ring a layer, truncated at the tail's start by design); SKIP_TAIL_START=end (P.42) writes none "
        "for those layers",
    ),
    "SERVING_LOAD": Setting(
        "auto",
        ("auto", "prefill", "full"),
        "DL.1 (OWNER 2026-12-16): which weights a model load holds. Under DECODER_SKIP=decode prefill never runs layers "
        "21-39 (decode runs them) and runs only layer 20's KV head (attn_hc, attn_collapse, attn_norm, compressor: the "
        "compressed KV and index keys, the candidate source), on every path (steady, resumed / replay, packed, the "
        "last chunk: the adapter marks every chunk not-last; acks-only chunks and runtime.compile too). prefill = the "
        "load leaves out every weight that can never run there: layers from the candidate source on (20-39) get no "
        "block but the KV sources' KV head (layer 20: attn_hc, attn_norm, compressor; no q_a / kv projection, indexer, "
        "attention, ffn_hc / ffn_norm, MoE), so 8.8 GiB a chip of layers 21-39 and layer 20's attention / indexer / MoE "
        "are never uploaded (results/PK8.1_report.md). Their window caches, served slabs and acks are unchanged. A "
        "prefill load asked to run a layer it left out (use_decoder_skip to off / exact, a chunk not marked not-last "
        "reaching layer 20) RAISES (tt/model.py TtDS41Model.require_full), never loads or falls back. full = every "
        "loaded layer's whole block (the Paris / end-to-end / accuracy loads, DECODER_SKIP off / exact / replay128). "
        "auto (default, the owner's decision) = prefill when the load's DECODER_SKIP is decode, else full. prefill with "
        "another DECODER_SKIP raises at load. Load-time (tt/runners/adapter.load_model keys the shared model by the "
        "effective value, so a batch never hands a prefill load to a run that needs the full one)",
    ),
    "SKIP_TAIL_START": Setting(
        "cap",
        ("cap", "end"),
        "P.43 (OWNER 2026-11-07): where a request's last chunk may start under DECODER_SKIP=exact / replay128, and where "
        "replay128's decoder tail starts, so that decode's window snapshot [cap - 128, cap) (cap = end // "
        "KV_BLOCK_SIZE x KV_BLOCK_SIZE, P.49, WINDOW_KV_KEEP=snapshot128) is computed for every layer. cap (the default) = "
        "relative to cap: replay128's tail starts at min(end - 128, cap - 128) (so it holds [cap - 128, end), 129 to "
        "192 rows) and the last chunk must start at or before it; exact's last chunk starts at or before "
        "min(end - 2688, cap - 2668) (the decoder is exact from start + 20 x 127, so rows >= cap - 128 are); both "
        "clamped at 0 / the request's start. The caller picks the start (TtDS41Model.last_start(end, request_start)); "
        "the model checks it on the last chunk (ValueError, never a silent pull-back) and writes every layer's "
        "snapshot. end = P.42's rule, relative to the prompt's end: the tail = the last <= 128 rows (from "
        "ceil32(end - 128)), exact's last chunk at or before end - 2688, no check, no snapshot for the layers "
        "replay128 runs on its tail. No effect under DECODER_SKIP=off or on a chunk not marked last",
    ),
    "KV_BLOCK_SIZE": Setting(
        64,
        None,
        "P.42: the serving engine's kv_block_size (tt-d-gen worker config dynamo.disagg.prefill.json kv_block_size; "
        "64 in every shipped config, 32 legal). The decode handoff's cap = (prompt_len - 1) // kv_block_size x "
        "kv_block_size (prefix_indexer.hpp reusable_prefix_cap): WINDOW_KV_KEEP=snapshot128 serves the window rows "
        "below it. P.49 (DS41-219): under PD_DISAGG tt-d-gen hands prefill actual_end = prompt_compute_end = "
        "prompt_len - 1 (types.hpp:101-110, prefill_writer.cpp:125-131), so the model computes decode's cap as "
        "actual_end // kv_block_size x kv_block_size (tt/attention.snapshot_cap); a one-token prompt (actual_end 1) "
        "gives 0 both ways. Set it to the deployed worker's value, or to its media_cut_multiple (2) when it has one: the "
        "stop is then any even position, and a request ending on a kv block is unchanged",
    ),
    "PACKED": Setting(
        "off",
        ("off", "on"),
        "OWNER 2026-11-19 (PB.1, bringup/PACKED_DESIGN.md): packed prefill, read per chunk (CALL-TIME, listed in "
        "bringup/hooks.py batch_call_settings, so both sides run in one load). on = a chunk carries up to 4 segments "
        "(tt/packed.ChunkDescriptor: lane i = rows [2048 i, 2048 i + 2048) of an 8192 chunk, each its own slot, start, "
        "end, global_write_start): token-wise work once over every row, attention per segment. off = today's single "
        "request per chunk. PB.3 (v1, tt/packed_device.py): read per chunk by the adapter's prefill_packed and the "
        "harness (packed_device.run_chunk); each segment's attention runs today's steps on its rows moved to lane 0's "
        "chips (one call a segment a layer); a lone segment in lane 0 is today's chunk, bit-identical",
    ),
    "PACKED_ATTN_ONECALL": Setting(
        "off",
        ("off", "on"),
        "PB.3A (OWNER 2026-11-19, bringup/PACKED_DESIGN.md s5 v2), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). With PACKED=on, a chunk of more than one segment (or one not in lane 0): on = the "
        "attention steps once a layer over every lane, each chip at its own lane's positions, slot caches and history "
        "(tt/packed_onecall.py: per-lane rope rows, the window region per lane, one sparse_sdpa over one table of every "
        "lane's history, the indexer ring once per segment with ring_indexer_score's natural_query_lane); off = "
        "PB.3's v1 loop (each segment's rows moved to lane 0's chips, today's steps per segment). Bit-identical to the "
        "loop (tests/packed/test_packed_oracle.py). Default off (the task's: off = PB.3's loop)",
    ),
    "PACKED_MOE": Setting(
        "off",
        ("off", "on"),
        "PB.4 (OWNER 2026-11-19, overseer 2026-11-20: bringup/PACKED_DESIGN.md s11 DECIDED), read per chunk (CALL-TIME, "
        "listed in bringup/hooks.py batch_call_settings). With PACKED=on and MOE_BLOCK_SRC=block: on = a packed chunk's "
        "pad rows (past each segment's run end, and every row of an empty or acks-only lane) are out of the MoE "
        "dispatch: the block's moe_head gets a padded chunk's actual_start / actual_end as per-device one-word tensors "
        "(0, r W + n_r) so SP row r's real rows are its first n_r (tt/packed_device.MoEPadSpan, "
        "ChunkDescriptor.moe_real_prefix): a pad row is not routed, dispatched, computed by the routed experts or "
        "combined, and moves no planner count; a chunk whose rows are all real calls the head as off. off = every row "
        "through the dispatch (PB.3A). Real rows bit-identical (tests/packed/test_packed_moe_block.py). Default off (the "
        "overseer's: on = the change; the gate sets it)",
    ),
    "PACKED_GATHER_HIDE": Setting(
        "off",
        ("off", "on"),
        "PB.3H (OWNER 2026-11-19 20:55), read per chunk (CALL-TIME, listed in bringup/hooks.py batch_call_settings). With "
        "PACKED=on and PACKED_ATTN_ONECALL=on (a chunk of more than one segment): on = every segment's history all-gather "
        "of the chunk (from its own slot's served cache, as off) runs on a gather sub-device (the grid's free column next "
        "to the 11 x 10 matmul grid) CONCURRENT with a layer's attention phase (wq_b, rope, sparse_sdpa, wo_a, wo_b) on "
        "the other sub-device (tt/gather_hide.py; deepseek_v3_d_p's sparse_sdpa-beside-push pattern): the history "
        "prefetches at the earlier layers' attention, the chunk's own tail periods beside the source layer's indexer "
        "query; off = PB.3A (the prefetches serial at the first engram wait, the tails serial at the source layer). Same "
        "bytes at the same rows (a data move). Default off (the task's: on = the change; the gate sets it)",
    ),
    "PACKED_LANE_BALANCE": Setting(
        "off",
        ("off", "on"),
        "PB.3M (OWNER 2026-11-19, overseer 2026-11-20 06:35), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). A mixed packed chunk (lanes at different history positions) is bounded by its longest "
        "lane: on = the one-ring indexer's all-gather moves each lane's key buffer only to that lane's own extent "
        "(ring_indexer_score lane_own_extent), not every buffer to the longest lane's (4 x the 547k lane's keys "
        "around the ring for 61k / 139k / 308k / 547k); off = PB.3K. The same scores (no lane reads past its "
        "kv_len). Default off (the task's: on = the change; the gate sets it)",
    ),
    "PACKED_HOST_FAST": Setting(
        "off",
        ("off", "on"),
        "PB.3K (OWNER 2026-11-19 21:00), read per chunk (CALL-TIME, listed in bringup/hooks.py batch_call_settings). "
        "The packed chunk's host costs off the critical path: on = the engram rows go up in uploads below tt-metal's "
        "32 MiB pinned-write threshold (non-blocking; one larger upload waits for the device's whole backlog under "
        "the command queue's lock, DS41-332), a packed chunk's per-segment served writes of the compressor run once "
        "over every lane (one row gather and one fp8 encode a cache a layer, then a slice and the cache write per "
        "segment), the index-key decodes run on a small core rectangle (their per-core value slots are their host "
        "cost), the chunk's id reads are enqueued back to back with one wait, every lane's rope rows come from one "
        "prepared copy program (tt/lane_rows.py); off = PB.3H. The same bytes at the same rows (data moves, row-local "
        "ops). Default off (the task's: on = the change; the gate sets it)",
    ),
    "PACKED_GLUED": Setting(
        "off",
        ("off", "on"),
        "PB.7 (OWNER 2026-11-20 09:00), read per chunk (CALL-TIME, listed in bringup/hooks.py batch_call_settings). With "
        "PACKED=on: on = a chunk is a glued chunk (tt/packed.GluedChunk): up to 6 segments back to back in the chunk's "
        "8192 rows, any lengths, no lane alignment or padding between them (only the chunk's tail is pad), a request "
        "that does not fit split at a kv block and continued in a later chunk; the engine sends the segments' ids back "
        "to back (drafts/tt_d_gen_packed_ask.md) and the model computes each segment's rows [start, cap) back to back "
        "(model rows). A glued chunk that is a lane chunk (every segment at row k 2048, <= 2048 rows: GluedChunk.as_lanes) "
        "runs the accepted lane path (every PACKED_* switch as set); any other glued chunk runs its token-wise work once "
        "and each segment's attention steps on its rows moved to rows [0, n) (tt/packed_device.GluedMover: today's "
        "steps, PB.3's v1 loop with row moves). off = the accepted 4-lane path (ChunkDescriptor). Default off (the "
        "task's: on = the change; the gate sets it)",
    ),
    "PACKED_GLUED_ONECALL": Setting(
        "off",
        ("off", "on"),
        "PB.7B (OWNER 2026-11-20, overseer 11:40), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). With PACKED=on, PACKED_GLUED=on and PACKED_ATTN_ONECALL=on: on = a glued chunk that is "
        "not a lane chunk runs its attention ONCE a layer with per-ROW segment arguments (tt/packed_glued.py: glued "
        "rope rows, a glued window region with each segment's carry block and per-row index lists, the compressor's "
        "served writes per segment row range, the indexer ring and top-k in per-chip passes with rolled rows, "
        "sparse_sdpa kv_lanes per pass), no row moves; off = PB.7's path (b) (each segment's rows moved to rows [0, n), "
        "today's steps per segment). Bit-identical to path (b) (tests/packed/test_glued_oracle.py). Default off (the "
        "task's: off = PB.7's path (b); the gate sets it)",
    ),
    "PACKED_GLUED_DYNAMIC": Setting(
        "off",
        ("off", "on"),
        "PB.7C (OWNER 2026-11-20 16:00 / 16:10), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). With PACKED_GLUED_ONECALL=on: on = a glued chunk's layout costs no program build and its "
        "indexer runs ONE ring call a layer: ring_indexer_score takes per-device query-row ranges (row range, key "
        "buffer, start, kv_len as runtime args; the lane -> buffer map not hashed) so a chip holding two segments scores "
        "both in the one call (no second pass, no rolled query copies); every other layout value (rope pieces, served "
        "index rows, valid lengths, window classes) is a runtime value or a table of the chunk's one descriptor upload. "
        "off = PB.7B's per-pass ring calls. Bit-identical to off (tests/packed/test_glued_oracle.py). Default off (the "
        "task's: on = the change; the gate sets it)",
    ),
    "PACKED_WARM_CONT1": Setting(
        "on",
        ("on", "off"),
        "PB.FX (OWNER 2026-11-21, DS41-373), read per runtime.compile call (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). on = the engine's packed warm-up (tt/packed_device.warm_glued_chunks) also runs a "
        "one-segment request split in two chunks of one slot, the second at a continuing, non-chunk-aligned start "
        "after a partial (non-whole) chunk: a lone segment runs today's single path (PackedChunk.trivial), whose window "
        "carry is then read from the slot's ring (attention._ring_carry_pages: to_layout, the owner gather, page "
        "copies, untilize, slice_write into the kept tail); no other kind reached it, so its 6 programs were built on "
        "the request path. off = the warm-up before PB.FX (the A/B's previous side). Warm-up only: no forward changes",
    ),
    "HIST_OWNED_LINKS": Setting(
        "2",
        ("2", "1"),
        "PB.HG (PACKED_HIST_OWNED=on, tt/owned_gather.py): fabric links (port cores) a direction of the owned history "
        "send (1 + 4 x links cores in the gather column; 2: 9 of the Galaxy's 10). Load-time (the sender's programs)",
    ),
    "PACKED_SEGS_MAX": Setting(
        8,
        (8, 6),
        "PK8.1 (OWNER 2026-12-01: 8 requests a packed chunk, 8 x 1024 tokens on 4 chips each), read ONCE at import "
        "(LOAD-TIME: it sizes load-time buffers and programs). The most segments (requests) a packed / glued chunk "
        "holds: tt/packed.GLUED_MAX, tt/packed_glued.GLUED_SEGS and everything sized by it (the chunk header's words "
        "tt/glued_derive.HDR_WORDS: 1 + 4 a segment rounded up to 16 = 48 at 8, 32 at 6; one carry block, one ring "
        "slot, one tail slot, one key buffer, one snapshot arrival counter set a segment; the derive / ids kernels' "
        "segment slots; the owned send's and the gather engine's segment slots; GluedRows pieces; the history tail "
        "buffer; the warm-up's segment counts 1..N). A chunk with more segments raises. 8 = the default; 6 = the cap "
        "and sizing before PK8.1 (the bring-up forks ds41/chunk_program / ds41/layer_send then run their option-off "
        "programs, the same programs as the original ttnn.chunk_program / ttnn.layer_send)",
    ),
    "MOE_SHARED_OWNER_MOVE": Setting(
        "fused",
        ("all_to_all", "fused"),
        "MX.1 (OWNER 2026-12-04, PK.1 fix 1), read per call (CALL-TIME, bringup/hooks.py batch_call_settings): how "
        "MOE_HEAD_ORDER=free's shared expert (the head's columns scatter, [S/SP, H/TP]) reaches the owner rows on the "
        "OWN_ROWS path (tt/moe_block_v2_adapter._own_rows). all_to_all = PB.7's: a TP all_to_all_async_generic (in 3 -> "
        "out 2), to_layout(y_own), add. fused = one ttnn.bringup.ds41.moe_block.moe_tail program (fork option "
        "MoEBlockConfig.shared_owner_tail, its owner-rows tail): each chip's column block of the other TP chips' owner "
        "rows moves over the fabric into their landing buffer while the workers tilize y_own, then tilize(y_own) + se "
        "(the same values and the same bf16 add: bits unchanged, placement-independent as the columns scatter). Both "
        "run on the same free-order block (no other program changes); the source order (single path) is untouched. "
        "Default all_to_all until the owner accepts the change",
    ),
    "MOE_HEAD_ORDER": Setting(
        "packed",
        ("packed", "free", "source"),
        "P1.2 (OWNER 2026-11-30 Phase 1: the single-request path runs model_bringup's computation): packed = free on a "
        "packed chunk (TtDS41Model.begin_packed .. end_packed, any segment count; tt/page_copy.packed_now), source on a "
        "single-request chunk (prefill_chunk / begin_chunk), decided per MoE call; each order its own block and prepared "
        "head (tt/moe_block_v2_adapter._BLOCKS), both built at warm-up (runtime.compile runs single and packed chunks). "
        "free = every chunk free (the path before P1.2). "
        "PB.7 attempt 2 (overseer OV-65, DS41-339 / DS41-341; the MoE block's head plan). MOE_IMPL=block, "
        "MOE_BLOCK_SRC=block, OWN_ROWS=on only. free = the fused moe_head's cross-TP sums in an order that does not "
        "depend on which TP chip owns a token row (fork options MoEBlockConfig.shared_scatter_columns and "
        "router_canonical_sum): the shared expert reduced by COLUMNS (y [S/SP, H/TP], each column's partials added in "
        "its column block's ring order, the ring halves by matmul core column; then one TP all_to_all into the chip's "
        "owner rows before the y_own + se add, tt/moe_block_v2_adapter, +~0.1 ms device a layer) and the router's "
        "logits partials summed in chip order (0 + 1 + .. once every one is in). A glued segment then gives the same "
        "bits wherever it lands in the chunk. A block whose chunk needs splits / row blocks / padding rows (the block's "
        "own tail) falls back to source. source = the fork's source order (the rows scatter: a row's adds in its "
        "destination chip's ring order, 1 bf16 ulp across TP chips; the router: the owner's partial first)",
    ),
    "PACKED_GATHER_ENGINE": Setting(
        "on",
        ("on", "off"),
        "GE.1 (OWNER 2026-12-01), read per packed chunk (tt/gather_hide.Hide; a held model takes another value through "
        "packed_common.switch / the settings snapshot). With PACKED_GATHER_HIDE=on and PACKED_HIST_OWNED=on (a "
        "chip-aligned packed chunk): on = the device-side gather engine (tt/gather_engine.py, ttnn.bringup.ds41.gather_engine: "
        "ONE launch a gather-hide region walks a static, deadline-sorted piece table built on the host at the chunk's "
        "start, paced by a control word the compute side writes; what is left at a deadline is drained there); off = "
        "GH.1's host-planned, host-launched pieces (GATHER_PLAN). Single requests: SINGLE_GATHER_ENGINE (GS.1). The "
        "same bytes at the same rows either way (data moves; only when and beside what)",
    ),
    "GLUED_CARRY_CHIPS": Setting(
        "on",
        ("on", "off"),
        "PK8.2 (OWNER 2026-12-02: the per-segment device cost of a packed chunk), read per call (CALL-TIME, "
        "packed_common.switch / the settings snapshot): the glued window send (tt/packed_glued.GluedSend, "
        "ttnn.bringup.ds41.layer_send's glued kind, one core a chip) copies a continuing segment's 128-row window carry into "
        "its region block only on the chips whose rows read it (the chips holding the segment's first 128 rows: "
        "GluedGeo.region_lists' carry reads), and each ring piece (a segment's last <= 192 rows into its window ring, "
        "named by its chip's local rows) only on that chip (WindowRing.own: the block is read from its owner); the fork "
        "option GLUED_CHIP_FILTER, the ranges and owners per-call values of the cached program. off = every chip copies "
        "every active segment's carry and every segment's ring pieces (the path before: 8 x (128 + 192) KiB a chip and "
        "layer at 8 x 1k on the send core). The same bytes in every block a window row or a ring read takes either way "
        "(bit-identical outputs)",
    ),
    "SINGLE_GATHER_MIN_CHUNK": Setting(
        8192,
        None,
        "GS.1 (owner: keep it on only where walls and device time drop), read per single chunk: with "
        "SINGLE_GATHER_ENGINE=on the engine takes a chunk only when the load's chunk is at least this many tokens. "
        "Measured at 5120 (engine at every rung vs off, one load, median of 12 walls / 5 profiled runs): wall 139k "
        "-1.15, 524k -2.69, 786k -0.87, 1M -0.57 ms, device -0.08 / +0.53 / +0.46 / +0.71 ms: the shorter attention "
        "phases need more regions (11 at 1M vs 7 at 8192) and their host work exceeds what the engine hides; 8192 at 1M "
        "+2.00 ms wall, +1.32 ms device. 0 = every chunk size",
    ),
    "GATHER_ENGINE_QUANTUM_US": Setting(
        60.0,
        None,
        "GE.1: the gather engine's quantum (the work between two reads of its control word: the most a region's "
        "compute end can be overrun by) in estimated us of a chip's sends (tt/gather_engine.SEND_BYTES_US)",
    ),
    "GATHER_ENGINE_MIN_HIST": Setting(
        393216,
        None,
        "GE.1 / CP.3 (OWNER 2026-12-15: two packed modes, the basic plan or the engine), read per packed chunk from "
        "runtime data (the chunk header's segment starts; tt/gather_engine.pick): with PACKED_GATHER_ENGINE=on the "
        "engine runs a chunk when its longest segment history (tokens) is at least this, or when GATHER_ENGINE_RULE="
        "count and at least GATHER_ENGINE_LONG_COUNT segments have a history >= GATHER_ENGINE_LONG_HIST; every other "
        "chunk takes GH.1's basic plan (GATHER_PLAN). Both plans are warmed at startup (runners/adapter.compile: the "
        "layouts the engine takes again with it off), so the choice builds no program. 0 = the engine at every "
        "history. CP.2 (results/CP.2_report.md, 54 packed cells, engine - basic paired walls): equal histories cross "
        "at 262144 (4x2k / 8x1k, tie at 229376), but one long request among short ones needs a longer history "
        "(4x2k_n1: 262144 +0.5 ms, 524288 -2.0; 8x1k_n1: 524288 tie, 1024000 -3.6): the longest history alone at "
        "393216 loses 12.6 ms of regret over the cells, at 229376 3.4; with the count term (this rule) 0.61",
    ),
    "GATHER_ENGINE_RULE": Setting(
        "count",
        ("count", "longest"),
        "CP.3 (OWNER 2026-12-15), read per packed chunk (CALL-TIME, hooks.batch_call_settings): which runtime "
        "quantities of the chunk's segment histories pick the engine (tt/gather_engine.pick). count = the longest "
        "history >= GATHER_ENGINE_MIN_HIST OR at least GATHER_ENGINE_LONG_COUNT segments with a history >= "
        "GATHER_ENGINE_LONG_HIST (CP.2's recommendation: regret 0.61 ms over its 54 cells; the sum of the histories "
        "predicts worst, 7.0-14.2); longest = the longest history alone (the rule before CP.3, without the long "
        "hiding PB.6L that CP.3 deleted: CP.1 / CP.2 measured it winning nowhere). The single served request takes "
        "the same rule with SINGLE_GATHER_ENGINE_MIN_HIST (one segment: the count term never fires)",
    ),
    "GATHER_ENGINE_LONG_HIST": Setting(
        229376,
        None,
        "CP.3 (GATHER_ENGINE_RULE=count): a segment history (tokens) at least this long counts as long. CP.2: with "
        "every request long the engine ties basic at 229376 (4x2k -1.67 / -0.34 ms, 8x1k -0.18 / -0.35) and wins from "
        "262144 (-1.3 / -0.95); 196608 loses (+0.46 / +0.49). 28 whole 8192 chunks",
    ),
    "GATHER_ENGINE_LONG_COUNT": Setting(
        4,
        None,
        "CP.3 (GATHER_ENGINE_RULE=count): the engine takes a packed chunk with at least this many long segments "
        "(GATHER_ENGINE_LONG_HIST). CP.2 at a longest history of 262144: 8x1k with 4 long ties (-0.32 / +0.00 ms), "
        "with 2 loses (+0.03 / +0.92), with 1 loses (+1.05 / +1.26); 4x2k with 2 ties (-0.80 / +0.46), with 4 wins "
        "(-1.30 / -1.25). 3 and 4 fit CP.2's cells equally (none has exactly 3); 4 is the measured side",
    ),
    "SINGLE_GATHER_ENGINE": Setting(
        "on",
        ("on", "off"),
        "GS.1 (OWNER 2026-12-01), read per single chunk (tt/single_gather.py; a held model takes another value through "
        "packed_common.switch / the settings snapshot). With HISTORY_GATHER_HIDE=on and HISTORY_FORMAT=bfp4 on a mesh "
        "with a free gather column (the Galaxy): on = a single request's KV-source history sends on GE.1's gather engine "
        "(ttnn.bringup.ds41.gather_engine: one table a chunk, one piece a source; the engine walks it beside every executed "
        "layer's attention phase on column 11 while the phase runs on the 11 x 10 compute grid, stops across every "
        "other step, and is drained at each source's first reader, L2 / L8 / L14); off = P.75's serial prefetch at the "
        "first engram wait. The same records at the same rows either way (data moves; only when and beside what)",
    ),
    "SINGLE_GATHER_MCAST": Setting(
        "on",
        ("on", "off"),
        "GS.1, read per single chunk: with SINGLE_GATHER_ENGINE=on on a 2D torus, on = each history piece (the whole "
        "mesh, every chip the same records) is sent by the gather engine's ports as 2D multicast branches (N / S half "
        "rings with E / W teeth, E / W half rows: each byte crosses each tree link once, the ring all-gather's link "
        "load); off = one unicast a destination (GE.1's port kernel: ~3.1 link crossings a byte on the 8x4 torus, "
        "~29 GB/s a chip received). The same bytes at the same rows either way",
    ),
    "SINGLE_GATHER_COVER_MS": Setting(
        1.0,
        None,
        "GS.1: the planning estimate of the history sends an attention phase hides at an 8192 chunk (ms at the "
        "engine's rate; scaled by chunk / 8192): with GATHER_ENGINE_SKIP=est a phase launches the engine only while "
        "the estimated walk is not used up by the phases launched before it (fewer regions: less host time). Measured "
        "(8192, 1M): 1.0 +0.95 ms wall (7 regions), 1.6 -0.36 ms (5 regions: source 14 drained 0.55 ms at L14)",
    ),
    "GATHER_ENGINE_HOST": Setting(
        "v2",
        ("v2", "v1"),
        "GE.2 (OWNER 2026-12-04 perf), read per single chunk (CALL-TIME: a held model takes the run's value through "
        "hooks.batch_call_apply): the host work of a single chunk's gather engine (tt/single_gather.py, "
        "SINGLE_GATHER_ENGINE=on, the single path at >= SINGLE_GATHER_ENGINE_MIN_HIST). v1 = GS.1's: the table built "
        "from torch rows and replicated per chunk, the first source packed (full grid) before the first region, every "
        "region's host calls with per-call imports and stamp logs. v2 = the table's bytes written in place into one host "
        "buffer every chip's shard shares (made once: tt/gather_engine.Engine.write_table_staged) and copied in one "
        "call, the region path without per-call imports / logs (SingleEngine._phase_v2; the stamped diagnostic path "
        "stays v1's). The same table bytes, launches (sub-device load, engine region, packs, STOP, clear, drains), "
        "programs and gathers either way",
    ),
    "GATHER_TABLE_SOURCE": Setting(
        "device",
        ("device", "host"),
        "DT.1 (OWNER 2026-12-04 serving rule: no host-side per-chunk derivation of tables), read per engine chunk "
        "(CALL-TIME: a held model takes the run's value through hooks.batch_call_apply): where the gather engine's piece "
        "table (tt/gather_engine.py) gets its per-chunk words, on the single path (tt/single_gather.SingleEngine) and "
        "the packed path (tt/gather_hide.Hide._e_init). device = the table's static rows (buffers, strides, pages, "
        "quanta, destination maps, ready bits, deadline slots) written once a plan shape as a device template "
        "(Engine.template, a bounded LRU), and every per-chunk word (each entry's row range from its segment's "
        "actual_start in the chunk header on the device, or the single request's start as a launch value; the piece's "
        "[a, b); empty entries cleared; the progress pages zeroed) derived by ttnn.bringup.ds41.gather_engine's DERIVE "
        "kind (one core a chip, one program for the mesh, runtime args only). host = the table built in Python and "
        "written each chunk (Engine.write_table / write_table_staged: the path before). The same table bytes either way",
    ),
    "FABRIC_PROGRAMS": Setting(
        "mesh",
        ("mesh", "per_chip"),
        "OP.1 (OWNER-delegated perf, EG.1's recommendation), read per call (CALL-TIME: a held model takes the run's "
        "value through hooks.batch_call_apply): how the ds41 fabric ops whose programs differ per chip only in "
        "runtime-arg values are launched: the gather engine's region / drain (tt/gather_engine.Engine), the owned sends "
        "(tt/owned_gather, chunk_program OWNED_SEND), the glued derive (tt/glued_derive, chunk_program DERIVE) and "
        "layer_send's fused window send (tt/window_send), snapshot once (tt/snapshot_send) and glued send "
        "(tt/packed_glued). mesh = the per-chip programs merged into as few mesh rectangles as merge (one program for "
        "the 8x4 torus; layer_send GLUED's first / last chips apart: 5), the differing words (chip index, peers, fabric "
        "connections) per-device runtime args (ttnn/ttnn/bringup/ds41/common/mesh_program.hpp): the same kernels and "
        "bytes, one dispatch instead of 32. per_chip = a program a chip (before OP.1). Each value is its own cached "
        "program (the op's key); runtime.compile's warm-up builds the run's value",
    ),
    "IDS_READ_ASYNC": Setting(
        "on",
        ("on", "off"),
        "HS.3 (OWNER 2026-12-05), read per chunk (CALL-TIME: a held model takes the run's value through "
        "hooks.batch_call_apply): the serving entries' ids readback (adapter._run / prefill_packed). on = column 0's "
        "reads and a mesh event enqueued on CQ 0 without a wait (tt/ids_read.PendingIds); the main thread goes straight "
        "on to the setup and layer 0's launches, and ONE native thread (tt/csrc/engram_host.cpp chain_start) waits for "
        "the event (ttnn.bringup.ds41.mesh_event_wait_handle: no GIL), puts the ids in natural order, writes the slots' id history "
        "and every engram layer's new tail, and hashes + tiles the first engram layer's rows into its staging; the "
        "engram worker only waits for it (one GIL release) and uploads. off = one blocking read before any of it (the "
        "old path). The same ids, history, tails and rows either way (host only)",
    ),
    "HOST_SETUP_CPP": Setting(
        "on",
        ("on", "off"),
        "HS.4 (OWNER 2026-12-05), read per chunk (CALL-TIME: a held model takes the run's value through "
        "hooks.batch_call_apply), with IDS_READ_ASYNC=on only: a serving chunk's host setup before layer 0. on = the "
        "ids' un-shuffle map, every segment's engram tails (take_engram_tail / note_tail), the slots' id-history notes "
        "and the C++ chain's tables and start in ONE C++ call for all segments (tt/csrc/engram_host.cpp chunk_setup, "
        "tt/model._setup_plan). off = the same work in Python (adapter._pending_ids / packed_device._nat_from_rows, "
        "DS41DeviceState.take_engram_tail / note_tail, model._chain_plan + PendingIds.start; the old path). The same "
        "ids, history, tails and rows either way (host only)",
    ),
    "HOST_UCLAMP": Setting(
        "on",
        ("on", "off"),
        "UC.1 (HW.2 fix, DS41-535), read per chunk (CALL-TIME: tt/host_clamp.ensure at model load and at every "
        "begin_chunk / begin_packed; a held model takes the run's value through hooks.batch_call_apply). The host's "
        "schedutil governor drops a core to 2.30 / 1.50 GHz while a thread blocks (layer 1's engram wait, a sync, the "
        "mesh mutex), and the thread runs slow for ms after it wakes. on = sched_setattr(SCHED_FLAG_KEEP_POLICY | "
        "KEEP_PARAMS | UTIL_CLAMP_MIN, util_min 1024) on every thread of the process (dispatch workers, engram pool / "
        "chain / worker, main, every other; new threads inherit it; the engram C++ pool and chain thread set it at "
        "their start, tt/csrc/engram_host.cpp): schedutil asks for the top P-state whenever the thread runs. "
        "Unprivileged; a kernel that refuses costs one warning. off = every thread back to its previous util_min (the "
        "old path). HW.2 prototype (hw2c, 21 rounds interleaved, 131k): walls -0.7..-3.0 ms a chunk, stall rate "
        "25.0 -> 17.9 %, lookup_pack 4.69 -> 3.61 ms. Host only: no device input, no program, no per-chunk value. "
        "Box alternative: the performance cpufreq governor (root; owner)",
    ),
    "HOST_WORKER_REPIN": Setting(
        "on",
        ("on", "off"),
        "WR.1 (HW.3 fix, DS41-546), read per chunk (CALL-TIME: tt/worker_repin.ensure at model load and at every "
        "begin_chunk / begin_packed; a held model takes the run's value through hooks.batch_call_apply). tt-metal pins "
        "one dispatch worker per chip to one CPU; a busy-poller of another process pinned to the same CPU (the Weka "
        "client's frontends on CPUs 1 / 2) keeps that worker waiting in the runqueue (HW.3: 28 ms a b2b run), and every "
        "mesh-wide parallel_for waits for it. on = read the live box when the value changes (load): the CPUs a foreign "
        "thread pinned to that one CPU holds >= 50 % of a 0.25 s window, and this process's threads pinned to one CPU "
        "that have run (the Galaxy host: one a chip on CPUs 0-31 and one a chip on 32-63); move each such thread on a "
        "contended CPU to a free CPU (not contended, its SMT sibling not contended, the least loaded by our pinned "
        "threads' on-CPU time first) with sched_setaffinity. off = every moved thread back (the old "
        "path). Nothing box-specific hard-coded (no contended CPU = nothing moved); a refused move costs one warning. "
        "Host only: no device input, no program, no per-chunk value. Box alternative: move the pollers' cores (root)",
    ),
    "GATHER_ENGINE_ALWAYS": Setting(
        "off",
        ("on", "off"),
        "EA.1 (OWNER 2026-12-04: one gather path instead of two; default off until the owner decides, FIX.50: "
        "re-measured as its own pick; the packed isolation gates run it on too), read per chunk (CALL-TIME: a held model takes the "
        "run's value through hooks.batch_call_apply): on = the gather engine takes every chunk with a history on both "
        "paths (packed: PACKED_GATHER_ENGINE=on, GATHER_ENGINE_MIN_HIST ignored; single: SINGLE_GATHER_ENGINE=on, "
        "SINGLE_GATHER_ENGINE_MIN_HIST ignored; SINGLE_GATHER_MIN_CHUNK, a chunk-size rule, still applies). off = the "
        "history thresholds pick the engine or GH.1's plan / the serial prefetch (the path before). The same bytes at "
        "the same rows either way (data moves; only when and beside what)",
    ),
    "SINGLE_GATHER_ENGINE_MIN_HIST": Setting(
        917504,
        None,
        "GS.1 (owner: nothing may get worse at short context), read per single chunk from runtime data: with "
        "SINGLE_GATHER_ENGINE=on the engine takes a chunk only when its start (its history, tokens) is at least this; "
        "shorter histories keep the serial prefetch. Both paths are warmed at startup (runners/adapter.compile), so the "
        "choice builds no program. 0 = every chunk with a history. Measured (8192, engine at every rung vs off, one "
        "load, median of 12 walls / 5 profiled runs; results/GS.1_report.md): wall 139k -0.65, 524k -1.35, 786k -3.08, "
        "1M +2.00 ms; device +0.10 / +0.85 / +0.93 / +1.32 ms: the engine's ~3 ms of host work a chunk shows below 1M. "
        "917504 (896k, between the 786k and 1M rungs) keeps the serial path up to 786k. CP.2 / CP.3 (the same rule as "
        "the packed chunk, tt/gather_engine.pick, with this cutoff): engine - serial paired walls within the noise from "
        "131072 to 786432 (-0.57..+0.40 ms), -0.85 / -0.89 at 1024000, +0.50 / +0.56 at 65536: 917504 stays",
    ),
    "PREFILL_END": Setting(
        "cap",
        ("cap",),
        "P.49 (OWNER 2026-11-12, contract change authorized from decode's review: Brian Liu 2026-11-06, Kartik "
        "2026-11-11). Where the serving runtime (tt/runners/adapter.py prefill_chunk) stops computing a chunk. cap (the "
        "default) = at decode's cap of the chunk's actual_end (snapshot_cap: actual_end // KV_BLOCK_SIZE x "
        "KV_BLOCK_SIZE): positions >= cap are pad (masked, not attended, never written: not the window ring, the "
        "snapshot, the compressed KV, the index keys or the engram id history); the chunk still runs at its fixed "
        "padded size and acks every layer with the engine's (actual_start, actual_end). A chunk whose cap is at or "
        "below its start computes nothing and only rewrites each layer's snapshot at cap before its ack. A non-last "
        "chunk ends on a kv block (starts are block-aligned and the chunk size a multiple of the block), so only the "
        "request's last chunk is shortened; decode replays [cap, prompt_len) itself. CU.1 removed end (P.42's path: compute and write every "
        "position up to actual_end); the switch stays for the frozen contract helper (tests/bringup/contract/caches.py) "
        "that reads it. Only the serving runtime reads "
        "it; the model's own layer calls take the end they are given",
    ),
    "RELOAD_REPLICA_MAP": Setting(
        "", why="Path to the Blaze reload ring producer map. Empty keeps the original served layers."
    ),
    "COMPRESS_KV_SERVE": Setting(
        "sources",
        ("sources", "alias"),
        "Migration-configs open point 8 (decode's review: reuse layers get compressed KV through alias_rows too). How "
        "1_compress_kv_r2 / 3_compress_kv_r1 serve the compressed-KV reuse layers (3-7 -> 2, 9-13 -> 8, 15-19 -> 14, "
        "21-39 -> 20; every layer of a source's ratio whose kv_source_of is that source). sources (the default, the "
        "path before) = the table lists those configs on the KV sources only; decode must then run "
        "DSV41_MIGRATION_COMPRESS_KV=sources to pair, and its reuse layers resume without compressed history. alias = "
        "the reuse layers' entries are their source's records (same noc_addr, size, positions and device group, as "
        "REINDEX_SERVE=alias does for the index keys): no slab of their own, nothing written for them; decode pairs "
        "with its default DSV41_MIGRATION_COMPRESS_KV=all and the KV Manager fills each reuse layer from its source",
    ),
    "REINDEX_SERVE": Setting(
        "alias",
        ("alias", "copy"),
        "P.42 (OWNER 2026-11-07, decode's review): how 4_index_k_r1 serves the re-index layers (24 / 28 / 32 / 36, "
        "INDEX_K_SERVED=fp8_row192). alias (the default) = their table entries are layer 20's records (same noc_addr "
        "and size, same positions, same device group): no slab of their own, nothing written for them (tt-d-gen's KV "
        "Manager reads each entry where it points; no check there or in tt-metal's table refuses entries sharing an "
        "address). copy = the path before (P.39): each re-index layer has its own slab, written with layer 20's rows "
        "in the same chunk (~96 MiB a chip a slot at 1M on 8x4)",
    ),
    "WINDOW_RING_CORES": Setting(
        8,
        None,
        "P.32 (WINDOW_KV_KEEP=ring | none): Tensix cores a chip (one row from (0, 0)) of the ring's small copies "
        "(ttnn.slice / ttnn.experimental.slice_write of <= 192 rows of 1 KiB, the untilize of a chip's own 160 rows): a "
        "dispatch's host cost on 32 chips grows with its per-core runtime args (DS41-145), and these copies move a few "
        "hundred KiB; within every box's grid and the Galaxy cap (MAX_WORKER_CORES)",
    ),
    "HOST_GLUE": Setting(
        "on",
        ("on", "off"),
        "P.21 (galaxy 8x4, owner pick 2026-10-31, opportunity #9): on = the model's load freezes every switch "
        "(core/model_settings.Settings.snapshot: settings.get serves the load-time values, no os.environ read per call; "
        "~1500 calls a chunk) and tt/mm_configs.py memoizes each matmul call site's program config (keyed by the "
        "weight / compute-config objects, dtypes and x's shape; ~190 calls a chunk). Values and configs are the same; "
        "an in-process environment change after the load needs settings.refresh(). off = every get reads the "
        "environment and every call rebuilds its config key (the path before P.21)",
    ),
    "NORM_GEMM_DTYPE": Setting(
        "on",
        ("on", "off"),
        "P.21 (owner pick 2026-10-31, opportunity #8; ATTN_SP32=on, NORM_IMPL=on): on = a norm whose only reader is a "
        "bfloat8_b GEMM writes bfloat8_b itself, packed from the fp32 DEST in one rounding (rms_norm fork option "
        "pack_precise): q_norm in the layers without an indexer, with the attention's softmax scale 512^-0.5 folded "
        "into its gamma at load (the q scale multiply goes; wq_b reads it directly). attn_norm keeps bf16 + q_a's "
        "typecast (a bfp8 attn_norm takes the fork's one-core-a-row-tile LOCAL mode: +2.3 ms of device a chunk). In the indexer layers "
        "q_norm writes bf16 and, through bfp8_twin, the indexer's bfp8 q_resid (typecast(bf16) bit for bit: the "
        "indexer's typecast goes). One rounding (fp32 -> bfp8) instead of two (fp32 -> bf16 -> bfp8, DS41-137); "
        "never below the reference's fp8 input. off = the norms write bf16 and the readers cast / scale (before P.21)",
    ),
    "MAX_WORKER_CORES": Setting(
        110,
        None,
        "Agent rule 18 (OWNER 2026-12-01, replaces every earlier wording; FIX.15, P1.4, P1.6d): on a Galaxy (cluster "
        "type GALAXY / TG / BLACKHOLE_GALAXY) AT MOST this many Tensix cores of a chip run MATMUL at the same time "
        "(the chassis' supply trips on a matmul's current step, di/dt); nothing else is capped. tt/cores.py: matmul "
        "programs (the program configs: worker_grid, 11 x 10 = 110 of the Galaxy's 12 x 10; grouped_matmul) and the "
        "cores of a fused op that run matmul compute (max_grid / mm_cores: sparse_sdpa, rms_norm, mhc_pre, "
        "mhc_post with stats, the RoPE fork, ring_indexer_score's score cores) stay within it (11 x 10); a fused "
        "op's non-matmul roles may use the whole 12 x 10 grid: the ring score's all-gather workers, and "
        "the MoE block (P1.7: no cap of its own - main's plans hold its matmul cores, the routed gate/up + down "
        "48 + 32 and the head's shared-expert engines <= 11 x 10, while its ports, relays, injectors, movers and "
        "accumulators take the whole grid; tests/test_p17_moe_plan.py checks the count), and every non-matmul op "
        "(CC.1: the index top-k and the engram pack too; tests/perf/test_core_audit.py lists any left) take the whole "
        "grid; inside a gather-hide region every op stays on its "
        "compute sub-device (the matmul grid). Results/P1.6d_report.md: the program-by-program map. Other boxes keep "
        "the full grid. 0 = no cap anywhere (the path before FIX.15, for comparison only; never on a Galaxy in service)",
    ),
    "POS_DYNAMIC": Setting(
        "on",
        ("on", "off"),
        "MB.2 (OWNER 2026-11-20, rule 20: serving never rebuilds): read per call (a call-time switch, hooks."
        "batch_call_settings). on = every per-chunk value of the single-request path is a runtime value: the RoPE / "
        "compressed-RoPE rows (one start = one glued piece: PB.7C's GluedRows), DeviceScalars, the served slab's history "
        "rows, the history tail and the server-order row are prepared page copies (tt/page_copy.py: page offsets and "
        "counts are value slots, one program a geometry; page_copy.dyn: the same parts PACKED_GLUED_DYNAMIC turns on for "
        "glued chunks, PB.MB), the "
        "window snapshot's block pattern is a value (one program for every last-chunk cap), the replay rotation is two "
        "page copies, the history pack and tail move fixed row counts, unpack_fp8_rows runs on the whole of its grid; the "
        "engine's ids are put into natural order ON THE DEVICE (tt/page_copy.IdsReorder: no second upload; the host "
        "keeps its readback for the engram hash); adapter.compile warms the finite set of shapes (a cold chunk, a "
        "continued one, a pulled-back partial last chunk with a replay). Bit-identical to off. off = the slices (one "
        "program a position / slot / history length) and the host ids re-upload",
    ),
}

# F137 (owner): every test runs these defaults; there is no max-precision device run and no max-precision path. FIX.8
# deleted the parity-only switches (NUMERICS, COMPRESSOR_X, ENGRAM_KV_QDQ, ATTN_IN_MM, WINDOW_SDPA and its _OUT /
# _SCORES / _PROBS / WINDOW_PIECES) with their code (tt/quant.py, tt/exact_mm.py, tt/window_exact.py). FIX.9 deleted the
# second expert pipeline (EXPERTS_KERNEL loop / unified, EXPERTS_IMPL fp4_decode, EXPERTS_DECODE, EXPERTS_COMBINE separate,
# SHARED_EXPERT_IMPL linear): the flat routed expert with the weighted combine and the flat shared expert are the only path.
settings = Settings("DS41_", TABLE)


# ---- the routed experts' pinned weight staging (flat_routed_expert bank_major.PinnedStager): tt-metal keeps at most its
# pinned-memory limit of host memory pinned (default 4 GiB, read at every pin request). The stager's 2 slots hold 2
# layers' routed experts (7.6 GB a layer at bfp4 / bfp4_mse, 13.6 GB at bfp8): below that, the chips past the limit take
# the slower issue-queue copy (same bytes) and their pins are redone every layer. Owner 2026-11-06: the limit is raised
# only while the routed experts upload (tt/experts.py: bank_major.pinned_upload around each layer's load, held across
# the model's layer loop) and restored after the last layer, the staging unpinned and freed; an explicit
# TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES (e.g. 0, the KMD 2.9 file-backed pin workaround) is kept as it is.
PINNED_LIMIT_ENV = "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"


def pinned_limit_bytes(impl: str | None = None) -> int:
    """2 staging slots x one layer's routed experts, rounded up: 16 GiB at bfp4 / bfp4_mse, 32 GiB with bfp8 weights
    (impl: an EXPERTS_IMPL value; None: the setting)."""
    return (32 if (impl or settings.get("EXPERTS_IMPL")).startswith("bfp8") else 16) << 30


def serving_load(decoder_skip: str | None = None, read=None) -> str:
    """SERVING_LOAD's effective value (DL.1): "prefill" (the load leaves out what DECODER_SKIP=decode never runs) or
    "full". ``decoder_skip``: the load's DECODER_SKIP (None: the setting); ``read``: the value reader (default
    settings.get; tt/runners/adapter.load_model passes the environment's, as bringup/hooks.batch_settings)."""
    read = read or settings.get
    skip = read("DECODER_SKIP") if decoder_skip is None else decoder_skip
    v = read("SERVING_LOAD")
    if v == "auto":
        return "prefill" if skip == "decode" else "full"
    if v == "prefill" and skip != "decode":
        raise ValueError(
            f"SERVING_LOAD=prefill leaves out the decoder layers' weights, which DECODER_SKIP={skip} runs: load with "
            "DECODER_SKIP=decode, or SERVING_LOAD=full / auto"
        )
    return v


def fabric_mesh() -> bool:
    """FABRIC_PROGRAMS=mesh (OP.1; call-time, bringup/hooks.py batch_call_settings): the ds41 fabric ops' per-chip
    programs merged into mesh programs (the ops' ``mesh_program`` argument)."""
    return settings.get("FABRIC_PROGRAMS") == "mesh"
