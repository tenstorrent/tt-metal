# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Every switch of deepseek_v41_flash_d_p in one table (core/model_settings.py). Environment variable =
``DS41_<NAME>``. Nothing else in tt/ or bringup/hooks.py reads the environment."""

from __future__ import annotations

from models.demos.common.bringup.core.model_settings import Setting, Settings

TABLE = {
    # ---- which model bringup/hooks.py:device_model returns
    "DEVICE_MODEL": Setting(
        "device",
        ("device", "hybrid"),
        "device = the all-device model (tt/model.py: the hidden state stays on the device from the embedding to the "
        "final norm, every block through run_block with the validated modules; M.1); hybrid = the CPU reference with "
        "the device steps swapped in, host in / host out around each step (bringup/hooks.py:HybridDeviceModel; "
        "debugging only)",
    ),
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
    "MATMUL_CONFIG": Setting(
        "galaxy",
        ("galaxy", "tuned", "auto"),
        "the program config of the model's dense ttnn.linear / ttnn.matmul calls (tt/mm_configs.py, P.23, owner "
        "comparison): auto = none passed, ttnn picks it (the path before P.23); tuned = the config a rule derives "
        "from the call's M, K, N, dtypes, fp32 DEST and the compute grid (swept per call site by "
        "tests/perf/test_matmul_sweep.py on the 2x2), auto where the rule has no entry (the rope pair permutation "
        "stays auto under tuned, as before P.19); galaxy (galaxy_8x4 P.19) = the best config of the 8x4 sweep of "
        "every distinct call (tt/mm_configs.GALAXY, keyed as program_config caches: shape, weight shape, dtypes, fp32 "
        "DEST, grid), tuned's rule for any call not in it. Dtypes, compute kernel configs, memory configs and the op "
        "sequence are the same either way",
    ),
    "MM_TUNED160": Setting(
        "on",
        ("on", "off"),
        "MB.9 (OWNER 2026-11-23; model_bringup 35d79c6720f, brought over by P1.2: the chunk's size picks the table, not "
        "the branch), read per call. "
        "on = the dense matmuls of a 5120 chunk on the 8x4 (160 rows a chip, and the 320 / 640 rows some of them pass) "
        "take the 8x4 re-sweep's configs (tt/mm_configs.GALAXY160; GMM160 for the grouped wo_a's knobs): each faster, "
        "deterministic and within the accuracy limits; a winner may change the fp32 summation order over K (DS41-390; "
        "OWNER rule 3: not a criterion) (results/MB.9_ladder.md on model_bringup); off = the path before (GALAXY / the "
        "rule; wo_a WO_A_GMM_*). Other chunk sizes make none of these keys: unchanged either way",
    ),
    "MM_TUNED256": Setting(
        "on",
        ("packed", "on", "off"),
        "FIX.45 (overseer, owner Phase 1 plan: configs keyed by chunk size): default on = every 256-rows-a-chip chunk, "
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
    "WO_A_CONFIG": Setting(
        "tuned",
        ("tuned", "auto"),
        "the program config of the batched attention output matmul (attn.wo_a, one weight per group: 2x1024x4096 . "
        "2x4096x1024 bfp8 a chip on 2x2, 8 calls a chunk; tt/mm_configs.py, P.24, owner comparison): auto = none "
        "passed, ttnn picks it (2D multicast, fuse_batch=False, in0_block_w 1: the path before P.24); tuned = the same "
        "2D-multicast family with fuse_batch=False at the widest in0 block whose CBs fit (32 tiles of K at K 4096): "
        "bit-identical to auto, 0.476 -> 0.116 ms a call (640 rows: 0.258 -> 0.068). Only with MATMUL_CONFIG=tuned "
        "(MATMUL_CONFIG=auto passes no config anywhere). Never MatmulMultiCoreReuseProgramConfig (DS41-113)",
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
        "(tt/indexer.py), the engram wkv (tt/engram_kv.py); the shared expert (tt/shared_expert.py) is bfp8 in the flat "
        "op's layout since P.12. The compressor's wkv / wgate / wk and the indexer's weights_proj are bf16 in "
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
        "(tt/engram_kv.py) read bfloat8_b; the routed experts' x / h were bfp8 already (EXPERTS_PRECISION=glm). The "
        "shared expert's x / h on MOE_IMPL=block (FIX.9, DS41-132): MoEDtypes.shared_activations (tt/"
        "moe_block_adapter.py:block_dtypes) - MOE_HEAD=fused: the engine's x / h tiles bfloat8_b "
        "(models/demos/moe_block/tt/se_engine3.py x_dtype / h_dtype; one typecast of x a layer for the engine and "
        "the x gather, the router keeps bf16 x); MOE_HEAD=ops: x cast for gate / up, h cast for down. Weights, "
        "fidelities (ATTN_FIDELITY HiFi2) and fp32 accumulation unchanged. bf16 = the path before FIX.7 (bf16 matmul "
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
    "ATTN_O_SUM": Setting(
        "gather_add",
        ("gather_add", "reduce_scatter"),
        "the wo_b partial-sum exchange over axis 1 ([S/SP, H] fp32): gather_add = all_gather + SFPU ttnn.add, then "
        "the chip's hidden slice (exact fp32, K-30); reduce_scatter = one CCL whose FPU add reads fp32 at about TF32",
    ),
    "ATTN_GLUE": Setting(
        "on",
        ("on", "off"),
        "P.15 (owner comparison 2026-10-20, glue report items 1, 2, 6): the attention / RoPE glue folded into ops. on = "
        "(1) the rope tail's pair interleave / de-interleave (tt/rope.py: ROW_MAJOR reshapes to 8-byte pages) as an "
        "exact 0/1 [64, 64] bf16 matmul after the bf16 cast (tt/rope.PairPerm, HiFi4: the one exact fidelity), at q, "
        "the attention output, the indexer q, the window kv and the compressor; the window layers keep the table's "
        "stored (interleaved) order like the compressed ones (no table transform); the output's re-interleave dropped "
        "by permuting wo_a's input rows at load; (2) the q head split through ttnn.experimental.nlp_create_q_heads_split "
        "(attention, indexer); (6) the attention output kept in bf16 (no bf16 -> fp32 -> bf16 of the 448 nope "
        "columns), nlp_concat_heads after wo_a, and the reduce-scatter's bf16 result handed to mhc_post where it takes "
        "bf16 (the residual casts only for MHC_FUSED's stats pass, which needs fp32). Exact (bit-identical up to the "
        "summation order of permuted dot products). off = the P.14 path. Not a precision switch. Measured P.15 (2x2, "
        "chunk 53248-55296, plain profile, off -> on): attention 114.36 -> 43.01 ms a chunk, indexer 34.97 -> 25.15, kv "
        "2.11 -> 1.24, compressor 2.38 -> 1.90, attn_residual 2.93 -> 3.29 (the A12 cast moved there), device sum "
        "202.19 -> 119.82 ms; programs 9772 -> 8892 (attention 3296 -> 2648); quick A/B on: chunk wall 201.8 ms (P.14: "
        "213.7; host-bound now), worst layer L03 0.99489 (P.14: 0.99488). Window attention L0 out path vs float64: "
        "rel 0.00736 off and on (HiFi4 + the fork high_precision sdpa 0.00136 both)",
    ),
    "ROPE_IMPL": Setting(
        "on",
        ("on", "off"),
        "P.17 (owner comparison 2026-10-22, precision-debt report J3, fusion report item 1): RoPE at the 34 sites a "
        "chunk (attention q and output inverse, indexer q, window kv, compressor ckv / k). on = ONE stock "
        "ttnn.experimental.deepseek_prefill.rotary_embedding_indexed per site on bf16 heads (tt/rope.rope_stock: Meta "
        "pair order with the rotation trans-mat, so every weight stays in checkpoint order; the 64-dim tail roped in "
        "place by rotary_offset, or the q nope prepended by concat_prefix; bf16 cos / sin [rows, 64] from the load-time "
        "table sliced per start (the op refuses fp32 cos / sin); inverse = the transposed trans-mat; kv_actual_global 0 "
        "on pre-sliced rows; the op's default HiFi4 + fp32 DEST); the attention q's 512^-0.5 folded into its bf16 input "
        "cast, wq_b / indexer wq_b writing bf16, kv_norm / k_norm writing bf16. off = the P.16 path (fp32 SFPU rope "
        "chains on de-interleaved weight rows, PairPerm at HiFi4). Requires ATTN_GLUE=on. Probe ds41_rope_stock/"
        "probe_002 (2x2, [1, 16, 1024, 512] bf16, tail vs float64): rel 0.0037 (one bf16 rounding 0.0017; HiFi2 "
        "0.0052), 0.09-0.10 ms a call",
    ),
    "NORM_IMPL": Setting(
        "on",
        ("on", "off"),
        "P.18 (owner comparison 2026-10-22, precision-debt report J4): the RMS norms (attn_norm, ffn_norm, the final "
        "norm, q_norm, kv_norm, the compressor's norm and k_norm; tt/norm.py). on = ttnn.bringup.rms_norm at the fork's "
        "normal settings (HiFi4, fp32 DEST): a column-split norm = ONE rms_norm(stats_out=True) (the chip's partial "
        "sums of squares) + one all_gather of those [S/SP, 32 B] partials over TP + ONE rms_norm(partial_stats=, "
        "stats_width=H, weight=, dtype=) (fork options of CHANGELOG 6); q_norm / kv_norm read their columns of the "
        "fused [wq_a | wkv] output in place (input_window=, no slice), kv_norm / k_norm write bf16 (dtype=); the "
        "compressor norm is the fork's default program. The statistic is FPU-grade (x^2 and the row sum read fp32 at "
        "TF32, DS41-44): probe ds41_norm_split/probe_002 (2x2, bf16-valued weights, vs float64) fp32 rows: rel 6.1e-4, "
        "median row-norm ratio -3.5e-4 (fp32 out), rel 1.77e-3 (bf16 out; one bf16 rounding 1.66e-3); bf16-valued rows "
        "-1.6e-4. off = the P.17 path (fp32 SFPU compositions: mhc_pre_xing_pack + slice + exact tp_sum + scale, eps, "
        "rsqrt, two multiplies; 8-15 calls a norm)",
    ),
    "GENERIC_OP_PREPARED": Setting(
        "on",
        ("on", "off"),
        "(P1.8: fabric_reduce_scatter is the native C++ op since NC.2; this flag only keeps its refusal checks, no "
        "prepared program runs.) P.1 (galaxy 8x4, owner focus: host time per chunk): on = every fabric_reduce_scatter (tt/ccl.py: the attention "
        "out sum_cols, the q_a tp_sum, compressor / indexer sums; 92 a chunk on the block MoE path) dispatches its "
        "cached descriptor as a prepared program (fork option prepared=True: ttnn.bringup.prepare_program once per "
        "descriptor, ttnn.bringup.run_prepared each call, no runtime argument re-applied); needs GLUE_FOLD=on "
        "(program_hash). off = ttnn.generic_op on the cached descriptor (the path before P.1). Same programs, same "
        "runtime arguments: device time and results unchanged",
    ),
    "GLUE_FOLD": Setting(
        "on",
        ("on", "off"),
        "P.19 (owner comparison 2026-10-22, the rest of the fusion report: items 4, 6, 7, 9 and the host overhead): "
        "on = (a) the mHC exchange as ONE fabric all_gather of the chips' fp32 partial hc rows [S/SP, 32] over TP, "
        "summed in mesh order inside ttnn.bringup.mhc_pre_xing (fork option partials=TP, exact fp32 SFPU adds; was "
        "typecast to bf16 + bf16 reduce-scatter + gather + typecast back, CCL_IMPL=fabric_bf16); (b) "
        "ttnn.bringup.mhc_post reading post / comb from the packed [S/SP, 24] mixes (fork option mixes=, no slices) "
        "and its stats pass taking the bf16 sublayer output as is (no typecast to fp32; the attention's and the MoE's "
        "bf16 reduce-scatter results); (c) fabric_reduce_scatter(program_hash=True): the cached descriptors carry a "
        "custom_program_hash (no per-call hashing of the kernel sources in generic_op); (d) the window path: no pad "
        "mask when the chunk is whole (end - start == chunk), the carry rows [start - 128, start) sliced from the "
        "previous chunk's kv rows when this chunk follows it, the server-order index row and the r2 caches' device "
        "scalars memoized per start; (e) the model's deallocations through the binding (no FastOperation wrapper). "
        "off = the P.18 path. (a) changes the rounding of the hc mixes' exchange (exact fp32 instead of bf16: closer "
        "to the reference's fp32 mixes); the rest are data moves",
    ),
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
    "HOST_HIDE": Setting(
        True,
        (True, False),
        "P.78 (OWNER 2026-11-18; with ENGRAM_ASYNC=on): hide the chunk's host time behind the device. The idle map at "
        "142k (tests/perf/test_host_idle_map.py): the device idled ~11 ms for layer 1's engram rows (worker: hash "
        "4.6 + gather 12.2 + upload 2.5 ms after layer 0's ~5 ms) and ~15 ms in layers 2-4, whose dispatch layer 14's "
        "engram job (gather, then a 134 MB upload on CQ 0) stalled right after the wait. True = the chunk's first "
        "engram layer's job hashes in numba (tt/engram_bfp8.ngram_hashes, bit-equal) and gathers on "
        "HOST_HIDE_THREADS threads; every later engram layer's job is submitted once the main thread has launched "
        "HOST_HIDE_DEFER layers past the first engram layer (the host then leads the device); every engram layer's "
        "rows go up sharded over TP (each chip its own 1 / TP share, one compiled tiling call: 1 / TP of the bytes "
        "on CQ 0) and are gathered over TP on the device (high_bw_all_gather into a load-time buffer a layer: a data "
        "move, +1 CCL a layer); GIL switch interval HOST_HIDE_SWITCH_MS. Same rows, same compute ops "
        "(bit-identical). False = P.6's worker: every job at begin_chunk, layer order, torch hash, "
        "ENGRAM_GATHER_THREADS, the rows replicated over TP by the upload",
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
    "ENGRAM_GLUED_ONECALL": Setting(
        "on",
        ("on", "off"),
        "EH.1 (OWNER 2026-11-28, HP.2 lever 1), read per job (worker thread). on = a glued chunk's engram job "
        "(TtEngramRows.stage_tp_glued, ENGRAM_HOST_IMPL=cpp, resident table) is ONE C++ call "
        "(engram_host_cpp.glued_job: a segment table of ids / tail / valid / row offset, one hash and one gather "
        "parallel_for over every segment, the tile-row addresses made once a staging, the GIL released once); off = "
        "one fill_job a segment (PB.7: a hash and a gather parallel_for each, the tile-row addresses rebuilt each "
        "call, the GIL re-taken after each). The same staged bytes (tests/perf/test_engram_onecall.py, "
        "engram_onecall_mismatch 0 over 56 layouts x every box's mesh). EH.1, 8x4, 4x2k glued, in-model A/B (7 "
        "alternating rounds): wall 105.69 -> 102.65 ms at 139264, 132.60 -> 130.67 at 1024000; engram exposed 5.42 "
        "-> 2.33 / 2.53 -> 0.22; L1 job 9.6 -> 7.2 / 9.4 -> 7.1 ms; single chunks unchanged (results/EH.1_engram.md). "
        "Default on",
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
    "HOST_HIDE_SWITCH_MS": Setting(
        0.5,
        None,
        "P.78, HOST_HIDE=on: the interpreter's GIL switch interval (sys.setswitchinterval, process-wide, set at the "
        "model's load; Python's default 5 ms). The engram worker re-takes the GIL after each GIL-free step (hash, "
        "gather, upload) while the main thread dispatches; at 5 ms each re-take waited up to 5 ms (layer 1's 4.6 ms "
        "'hash' while the main thread launched layer 0). ENGRAM_HOST_IMPL=cpp: not set (the job takes the GIL back "
        "once after its one C++ call, and once after the upload)",
    ),
    "ENGRAM_HOST_IMPL": Setting(
        "cpp",  # owner 2026-11-19: shipped (bit-identical; no numba, no process-wide GIL tweak)
        ("numba", "cpp"),
        "what does the engram host work of a chunk (the n-gram hash, the gather of the resident bfp8 rows into TILE "
        "bytes, the bfp8 pack of ENGRAM_TABLE=mmap rows and of the resident build). numba = tt/engram_bfp8.py's "
        "kernels (the process needs numba; HOST_HIDE sets the GIL switch interval HOST_HIDE_SWITCH_MS, since the "
        "worker's job between its GIL-free steps runs torch operations that each release the GIL and wait up to a "
        "switch interval to take it back while the main thread dispatches). cpp = tt/engram_host_cpp.py "
        "(tt/csrc/engram_host.cpp, built on first use by torch.utils.cpp_extension: no ttnn build), bit-identical "
        "(tests/test_engram_host_cpp.py: real prompt ids and hasher, both layers' real rows): HOST_HIDE's fill_tp "
        "job is ONE C++ call (valid prefix, tail, hash, range check, gather into every chip's share; GIL released "
        "once, a pool of std::threads), so the GIL switch interval is left at Python's default. CPU bench "
        "(tests/perf/bench_engram_host_cpp.py, 5120 tokens, 32 chips, 24 threads, another Python thread spinning): "
        "job 7.9 ms (cpp, 5 ms interval) / 3.1 ms (cpp, 0.5 ms) vs 168 / 17 ms (numba); alone 2.1 vs 2.1 ms. "
        "Default numba until measured on the device",
    ),
    "HOST_HIDE_DEFER": Setting(
        3,
        None,
        "P.78, HOST_HIDE=on: the later engram layers' jobs are submitted after the main thread launched the first "
        "engram layer + this many layers (layer 4 with layer 1 first): past the source layer 2 (10.7 ms of host), "
        "where the host starts to lead the device. Sweep at 142k (median of 14): 1 / 3 / 5 / 7 -> 94.4 / 93.5 / 94.2 "
        "/ 94.9 ms (within noise)",
    ),
    "HISTORY_FORMAT": Setting(
        "bfp4",
        ("bf16", "bfp4"),
        "P.77 (OWNER DECISION 2026-11-18: everything optimized from now on is on a 4-bit compressed-KV path, as the "
        "reference: fp4 e2m1 + e4m3 per 16, ds41_ref.py:78; only with STATIC_TABLES=off, HISTORY_GATHER=rows): the "
        "format of the compressed history sparse attention reads. bfp4 = every chip packs ITS OWN served bf16 rows into "
        "320 B bfloat4_b row records (slice + tilize + ttnn.bringup.ckv_bfp4, SFPU round to nearest even) into a local "
        "record buffer BEFORE the gather (P.11's pack-before-gather), every chunk from the served rows (no private "
        "copy: right whoever wrote the slot); the whole-mesh high_bw_all_gather moves the records (320 instead of 1024 B "
        "a row) into the persistent history buffers (3.2x smaller), read by the sdpa fork's ROW_BFP4 + kv_window (the "
        "bf16 window region). The chunk's own rows (P.75's tail) packed the same way before their tail gather. The "
        "served compress_kv cache stays bf16 (decode reads it; owner). bf16 = the P.74 / P.75 bf16 history (BF16 + "
        "kv_window)",
    ),
    "BF16_ACTIVATIONS": Setting(
        "on",
        ("on", "off"),
        "P.20 (owner comparison 2026-10-22, precision-debt report J5): the activations DeepSeek's GPU code keeps in bf16 "
        "(bringup/official_taps.yaml) held in bf16 on the device. on = the four mHC residual streams (embedding, "
        "engram add, attn / ffn residual: block boundary and h_mid, tt/common.stream_dtype) bf16 (the mHC forks read "
        "them exactly into their fp32 DEST and write them with one rounding, fork option: bf16 streams), the "
        "collapses (attn_in / ffn_in) bf16, attn_norm and the final norm bf16, the attention-input projection's "
        "exchanged [wq_a | wkv] output and q_resid (q_norm) bf16, wo_a writing bf16, the compressor's normed latent "
        "bf16 (the rope and wk read it), the engram projection bf16 (engram_kv), with no casts between them. fp32 stays "
        "where the reference is fp32: the hc mixes, the Sinkhorn, every norm's statistic and the engram gates (fp32 "
        "SFPU math on the exact bf16 values), the router; every matmul keeps its fp32 accumulation (FP32_ACC). off = "
        "the P.21 path (fp32 streams, collapses, attn_norm, q_resid, latent; casts to bf16 at each consumer)",
    ),
    # ---- router (tt/router.py)
    "ROUTER_IMPL": Setting(
        "fused",
        ("fused", "ops"),
        "P.22 (owner comparison 2026-10-22: Marko Staletovic's fused MoE routing, fewer host calls): everything after "
        "the gate matmul (sqrt(softplus), the recentred bias added for the selection only, top 6, the gather of the "
        "unbiased scores, (sum + 1e-20) normalization, route scale 1.5). fused = ONE stock "
        "ttnn.experimental.deepseek_prefill.moe_grouped_topk (Marko's fused gate; tt/router.py:fused_gate: "
        "n_groups=1, score_func='sqrtsoftplus', stable_sort=False, fp32_selection=True; the bring-up fork with "
        "fp32_activation retired 2026-11-06, upstream #60550 selects in fp32 with its own fp32-accurate "
        "sqrt(softplus)): the selection keys (full fp32 compare) and the normalization in fp32 on the SFPU (K-23), "
        "weights written bf16 (the reference's own dtype: model.py Gate returns weights.type_as(x); the experts read bf16 weights "
        "either way), ids uint16; the bias as a load-time [max_rows, E] fp32 tensor (the op takes a full-shape bias). "
        "ops = the P.21 chain (softplus, sqrt, add, topk, gather, sum, add, multiply, div: 9 calls after the matmul). "
        "The gate matmul is the same in both. Not a precision switch beyond the weights' bf16 output",
    ),
    # ---- routed experts (tt/experts.py)
    "INDEXER_GLUE": Setting(
        "on",
        ("on", "off"),
        "P.16 (owner comparison 2026-10-20, glue report items 3, 7, 8, 9, 10): the indexer / shared-source glue folded "
        "into ops or computed once. on = (3) layer 20's candidate block max (max over 8 keys) written by "
        "ttnn.bringup.ring_indexer_score_dsa's writer as a second output (fork option block_max_out; was 8 strided "
        "slices + 7 maximum of the scores), the newest block pinned there too; (8) the re-indexer's candidate bias "
        "applied by the score op's writer (fork option block_bias: blocks whose bias is -inf written -inf; was "
        "repeat_interleave x 8 + add of [Sq, T]); (7) the KV source's gathered compressed history, the index list of "
        "a shared top-k and the tiled index keys computed once per (source, chunk) and reused by the reader layers "
        "(tt/sparse_attention.ChunkMemo, freed after their last reader); (9) the RoPE cos / sin rows (and the "
        "indexer's TP split of them, the compressed-row rows) computed once per (table, start), and the router's "
        "weights handed to the weighted experts (no dense scatter, no to_layout + gather); (10) the indexer gates "
        "written bf16 by their linear and reduce-scattered once (the RS block is the chip's query rows: no all_gather, "
        "mesh_partition or casts), the compressor partial written in the CCL's partial dtype. off = the P.15 path. "
        "Data moves and the same roundings (the bf16 partials as q_a's, P.6): not a precision switch. Measured P.16 "
        "(2x2, chunk 53248-55296, plain profile, off (P.15) -> on): indexer 25.15 -> 12.94 ms a chunk, attention 43.01 "
        "-> 40.56, router 1.82 -> 1.47, experts 17.18 -> 16.82, compressor 1.90 -> 1.79, kv 1.24 -> 1.18; device sum "
        "119.82 -> 104.28 ms; programs (4 chips) 8892 -> 7800 (indexer 660 -> 376, attention 2648 -> 2244, kv 928 -> "
        "800, compressor 1048 -> 964, router / experts 480 -> 384 each). Score op alone (layer 20's shapes): 1.68 ms, "
        "+ block max and pin 1.96, + bias 1.69. Quick A/B: chunk wall 197.0 (off) -> 171.9-175.7 ms (on); layers equal "
        "to 1e-5 (worst L03 0.99489 / 0.99490)",
    ),
    "EXPERTS_IMPL": Setting(
        "bfp4_mse",
        ("bfp8", "bfp4", "bfp4_mse", "bfp8_down4"),
        "FIX.22 (owner 2026-11-04: bfp4_mse is the shipped default; P.28's A/B rung last err_final_hidden 0.140 vs "
        "0.190 for bfp4, same bytes, device +1.9 ms / wall -1.0 ms at 51200, within noise). P.27 (owner 2026-11-02, "
        "A/B by P.27 / P.28 / P.29; P.27 had committed bfp8, P.28 set it back to bfp4): bfp8 / bfp4_mse / bfp8_down4 on "
        "MOE_IMPL=block too (the block takes the laid-out op in its dtype). bfp4_mse = bfloat4_b with each 16-value "
        "group's shared exponent (along K, inside one ue8m0 block) chosen on the host at load by least squared error "
        "between the group's largest exponent and one below (the large values saturate at 7; ties: the largest), handed "
        "to ttnn as values bfloat4_b packs losslessly (asserted at load; tests/test_experts_bfp4_mse.py); bfp8_down4 = "
        "w1 / w3 bfloat8_b (exact), w2 bfloat4_b with the bfp4_mse rounding (flat op fork option down_weights_bf4, "
        "from the down tensor's dtype). Each value has its own expert cache names; tt/experts.py:expert_weight_round "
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
    "EXPERTS_XG_PINNED": Setting(
        "off",
        ("off", "on"),
        "Overseer measurement hack (owner 2026-10-27, until the new flat expert op lands): on = the column gather of "
        "the routed experts' x (weighted_combine.gather_x) writes one persistent DRAM buffer, so "
        "flat_routed_expert_with_program (whose program key bakes xg's address) hits its program cache on every "
        "warm run; off (shipped) = a new gather buffer a call (56 addresses over 5 runs: never warm, F196 census). "
        "Moot since FIX.5 with EXPERTS_PROGRAM_KEY=patch (the shipped default: the op's key holds no address); it "
        "matters only with EXPERTS_PROGRAM_KEY=addresses",
    ),
    "EXPERTS_PROGRAM_KEY": Setting(
        "patch",
        ("patch", "addresses"),
        "FIX.5 (owner order 2026-10-27): how flat_routed_expert_with_program keys its program cache. patch (shipped) = "
        "the op's patch_addresses: no buffer address in the key, every one (x, y, arena, counts, words, weights, the "
        "combine's arena CBs; the combine's runtime args when its extra_addrs change) patched on a hit, so the 40 "
        "layers share one program per pass and a new gather buffer (xg) never rebuilds it; addresses (the op before) "
        "= every baked address in the key: a new xg address a call is a miss (+20..40 programs a 40-layer chunk, ~0.5 "
        "s of host each, never warm under F196). Bit-identical outputs (tt/perf_flat_program_key.py). MOE_IMPL=flat "
        "only: the block's exchange calls the op address-keyed (it pins its buffers instead)",
    ),
    "EXPERTS_LAYOUT": Setting(
        "marko",
        ("legacy", "marko"),
        "the flat expert op's work layout (owner 2026-10-27: Marko's by default after the 2x2 A/B, device 65.74 vs 68.10 ms / chunk on our layout, experts 15.88 vs 17.85, L.last within limits): legacy = the plan before "
        "his DRISC-only / even-split defaults (the cached weights and numbers so far); marko = his defaults plus what his "
        "MoE block passes per model (rows_hint = expected rows an expert, one x helper; moe_block.layout_of). marko "
        "re-lays out the cached weights (new cache files)",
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
    "EXPERTS_PREFETCH": Setting(
        "on",
        ("on", "off"),
        "Load time only (upload/README.md): after a layer's routed experts are uploaded, the next layer's weight cache "
        "(set_load_order) is read into the fork's pinned host staging in the background (flat_expert.prefetch_cached: "
        "its bank-major files), so the read overlaps that layer's dense weight load. No effect on a miss. off = each "
        "layer reads its own files when it loads them. Device bytes identical either way. The staging (2 slots x a "
        "layer) stays pinned only when tt-metal's pinned-memory limit covers it: the upload raises it to "
        "pinned_limit_bytes() while it runs (bank_major.pinned_upload) and restores it after",
    ),
    "EXPERTS_PRECISION": Setting(
        "glm",
        ("full", "glm"),
        "the routed experts' and the shared expert's own precision on the flat op (tt/experts.py, tt/shared_expert.py; "
        "MATMUL_FIDELITY stays the rest of the model's): full = the expert matmuls at MATMUL_FIDELITY with fp32 DEST, "
        "the flat op's x / h / y as bf16 tiles; glm (P.4, owner comparison 2026-10-18) = Marko Staletovic's flat "
        "expert as GLM-5.3 runs it (glm53_flash_d_p/tt/experts_ag.py): the expert matmuls at LoFi, x and h tiles bfp8 "
        "(x_bf16 = h_bf16 = False), y bfp8 TILE (y_bf16 = False; combine reads bfp8 TILE), fp32 DEST in gate/up and "
        "down (down_fp32 = True, GLM_AG_DOWN_FP32's default). Combined with EXPERTS_IMPL=bfp4 for GLM's weight format. "
        "P.4, 2x2, chunk 53248-55296, plain profile, flat: experts 128.9 (glm + bfp4) vs 149.2 ms (full + bfp8) per "
        "chunk (the deleted separate-combine chain); ladder last (glm + bfp4) worst layer L03 0.99524, state min 0.99710; "
        "layer-0 experts vs CPU rel 0.131, bias +3.4 % (DS41-64)",
    ),
    "COMBINE_ACC": Setting(
        "bf16",
        ("fp32", "bf16"),
        "P.9 (owner comparison 2026-10-20, option B): the routed experts' weighted combine's running sum of each "
        "home token in its accumulator core's L1 (combine_rf sparse_combine_rf acc_dtype): fp32 = 20 KB a token, so the "
        "free cells' 9 accumulators hold <= 558 tokens and a 2x2 chip's 1024 home tokens run in 2 passes (the flat expert "
        "streams every expert's weights twice a layer, DS41-69); bf16 = 10 KB a token (the packer's L1 accumulation adds "
        "each weighted row from fp32 DEST onto a bf16 sum: one bf16 rounding per added row; the weight multiply "
        "unchanged, at fp32 DEST), so the chunk runs in ONE pass (asserted, tt/experts.py). Same fixed summation "
        "order (det): calls stay bit-identical. bf16 is the default since the owner accepted P.9. P.9, 2x2, chunk 2048, synced experts call, shipped glm precision: 5.74 ms (2 passes) -> 4.29 "
        "ms (1 pass) at layers 0 and 24; full precision vs float64 (128 tokens) fp32 rel 0.0029, bf16 0.0041, bf16 vs "
        "fp32 0.0029 (bias -2.3e-4)",
    ),
    "COMBINE_PLANNER": Setting(
        "multi",
        ("one", "multi"),
        "P.11 (owner comparison 2026-10-20): the routed experts' weighted combine's per-call planner "
        "(combine_rf combine_planner_prepare, column mode: the column's experts, id offset, passes, the det order table) "
        "on one = ONE core per pass (today's program; ~1.57 ms a layer at 1024 home tokens per chip, DS41-73); multi = "
        "the column multi-core planner (Marko Staletovic's V2 multi-core structure ported to the column options: up to "
        "32 cores per pass, chunks of a home's tokens, count exchange, row slices, det order lists per chunk), its "
        "outputs bit-identical to the one-core planner's (fork tests/unit/test_column_planner_mc.py), so the model's "
        "numbers do not change. Not a precision switch",
    ),
    "FFN_NORM_DTYPE": Setting(
        "bf16",
        ("fp32", "bf16"),
        "P.8 (owner comparison 2026-10-19): the dtype ffn_norm writes (tt/norm.py, gather=True): fp32 = today's; bf16 = "
        "the normalized row rounded once to bf16 by the last multiply's packer, so the row all-gather moves half the "
        "bytes; the router (bf16 x @ bf16 gate) and the experts / shared expert read it as is (no conversion op)",
    ),
    "EXPERTS_SUM": Setting(
        "gather_add",
        ("gather_add", "reduce_scatter"),
        "the dispatch groups' expert partials (and the shared expert's TP partials, tt/shared_expert.py) [S/SP, H] fp32 "
        "summed over axis 1: gather_add = all_gather + SFPU "
        "ttnn.add, then the chip's hidden slice (exact fp32, K-30); reduce_scatter = one CCL whose FPU add reads fp32 "
        "at about TF32",
    ),
    "MOE_IMPL": Setting(
        "block",
        ("flat", "block"),
        "the MoE layer (tt/MOE_BLOCK.md; owner decisions 2026-10-27, reports/moe_block_decisions_2026-10-27.md, an A/B "
        "on the 2x2). Default block: OWNER DECISION 2026-10-28 (FIX.6), the one configuration is the block MoE with its "
        "fused head (MOE_HEAD / MOE_TAIL fused) on the torus. Evidence (supervision.md 06:20): 8x4 FABRIC_2D_TORUS_XY, "
        "one 5120-token chunk, 40 layers, device 219.5 / 233.9 / 237.5 / 249.1 / 284.4 ms at context 0 / 50k / 100k / "
        "200k / 500k vs flat on FABRIC_2D 308.1 / 314.6 / 323.3 / 338.0 / 375.7; warm host wall 615-646 ms vs 672-1005; "
        "L.s10240 PASS (top5 1.0, final hidden rel 0.192) and L.smoke Paris with block on the torus. The galaxy boxes "
        "open FABRIC_2D_TORUS_XY; flat on the torus hangs at the first MoE call (DS41-130) and block's fused head does "
        "not build on 8x4 FABRIC_2D lines (DS41-129), so FABRIC_2D is no longer a target on the Galaxy (owner: 'I don't "
        "care about fabric2d if torus works'); flat stays selectable (the FABRIC_2D boxes, comparisons). "
        "flat = today's steps: router (ROUTER_IMPL), routed experts "
        "(flat op + weighted combine), shared expert (flat op), moe_add. block = Marko Staletovic's MoE block "
        "(models/demos/moe_block, tt/moe_block_adapter.py) for all four, in the experts step: x as ffn_norm gathers it "
        "(D2: the block's x_gathered input, ffn_norm unchanged); the block's ops router (D3: partial logits over H/TP, "
        "reduce-scatter, softplus + sqrt, router_topk) with this model's gate weight, recentred selection bias, route "
        "scale 1.5, top 6; the ops head (D4); the shared expert as ttnn matmuls at LoFi with bfp8 weights (D5); the "
        "routed experts as our FlatRoutedExpert (bfp4, weights_nk, our weight cache, EXPERTS_LAYOUT: D6, marko = the "
        "block's own layout_of) in the block's "
        "token exchange (owner dispatch, flat experts + combine in one program) with the fixed combine order (D7: the "
        "exchange's deterministic planner); EXPERTS_PRECISION=glm only (D8); lines or a torus (D10 lines on the 2x2; D14 torus, the Galaxy's fabric since FIX.6). MOE_HEAD picks the "
        "head",
    ),
    "MOE_HEAD": Setting(
        "fused",
        ("ops", "fused"),
        "MOE_IMPL=block only (tt/MOE_BLOCK.md): the MoE block's head. ops = a program a stage (D4): ffn_norm gathers x, "
        "the block's ops router and ttnn shared expert, the exchange's fixed combine order (D7). fused (default: owner "
        "decision 2026-10-27, after the 2x2 A/B - device 61.97 vs 66.9 ms a chunk, MoE section 17.45 vs 22.03, clean "
        "wall 102.2 vs 160.6; flat 65.74 / 138.0; the ladder at the ops head's metrics) = Marko Staletovic's fused head "
        '(owner decision 2026-10-27 "go with fused head"): one program a chip - x gathered over TP on its ports (ffn_norm then does not gather), the '
        "shared expert engine (bfp8, LoFi as D5, clamped SiLU 10) with its row reduce-scatter, the router (logits HiFi3, "
        "fp32 sums, sqrt(softplus) with the fp32 softplus, + bias, top 6, weights / sum x 1.5), the routing exchange, "
        "the combine planner and dispatch prep; its planner has no fixed combine order, so the combine snaps each term to "
        "2^-19 (owner decision 2026-10-27: keep the snap - it supersedes D7 for the fused head; order-independent fp32 "
        "sums: bit-identical runs; DS41's routed sums peak at 5.4, under 2^24 x 2^-19 = 32 - wrong on real prompts: "
        "FIX.23 measured up to 21376 in layers 15-39, see COMBINE_SPLIT)",
    ),
    "COMBINE_SPLIT": Setting(
        "on",
        ("on", "off"),
        "MOE_BLOCK_SRC=main (FIX.23, DS41-235; ported by P.50): the combine's order-free sum. The combine adds each "
        "token's routed terms in fp32 in packet-arrival order; the snap (2^-19) makes those adds exact - so the sum the "
        "same in any order - only while a sum stays below 2^24 x 2^-19 = 32. The code prompt's routed sums reach 21376 "
        "(layers 15-39; the novel prompt's first tokens too), so off (the single sum) gives different outputs for "
        "identical inputs (DS41-233 / DS41-234). on = MoEBlockConfig.combine_snap_split: each term split into hi (a "
        "multiple of 2^-1) and lo (the rest, a multiple of 2^-19), two exact fp32 sums, hi + lo rounded once: "
        "order-free up to 2^23 (the routed_experts_combine fork; a second fp32 sum a token in the accumulators' L1). "
        "Values: the exact sum of the snapped terms, bit-identical to off wherever off was exact. Default off until "
        "the owner decides from P.50's A/B (owner 2026-11-12)",
    ),
    "SE_PACK_PRECISE": Setting(
        "on",
        ("on", "off"),
        "MOE_HEAD=fused, GEMM_INPUTS=bfp8 (FIX.9, DS41-132): the fused head's shared expert packs its bfp8 h with "
        "bfp8_pack_precise - one rounding from fp32 DEST at the 16-value group's shared exponent, as ttnn.typecast "
        "packs its bfp8 x and as the reference casts h to fp8 once (models/demos/moe_block/tt/se_engine3.py "
        "pack_precise; MoEDtypes.shared_pack_precise). off = the packer's default: first to 7 bits at each value's own "
        "exponent, then at the shared one (ties away twice, tests/test_bfp_packer_rounding.py). Same format and "
        "speed. 8x4, layer 0, fused head's shared expert vs float64 native (tt/perf_se_activations.py): off rel 0.01704 "
        "bias +0.0074, on 0.01647 / +0.0063 (bf16 x / h: 0.01158 / -0.0085); head 462.2 vs 463.9 us a call",
    ),
    "MOE_TAIL": Setting(
        "fused",
        ("ops", "fused"),
        "MOE_IMPL=block only (tt/MOE_BLOCK.md): the MoE block's tail, the combine's owner rows back to [S/SP, H/TP]. ops "
        "= a program a stage: tilize, + the shared expert's owner rows, all_to_all_async_generic over TP. fused = Marko "
        "Staletovic's TailA2A (models/demos/moe_block/tt/tail_a2a.py; the default, owner decision 2026-10-27 after the 2x2 "
        "A/B: device 61.2 vs 61.97 ms / chunk, alternating clean walls 110.8 / 110.8 vs 120.0 / 125.2, ladder "
        "metrics identical): the same three in one program a chip, the tilize and add under the "
        "sends; the same output (bf16 TILE, then GLUE_FOLD's typecast as for ops)",
    ),
    "MOE_BLOCK_SRC": Setting(
        "block",
        ("carried", "main", "block"),
        "MOE_IMPL=block, MOE_HEAD=fused only: which MoE block runs the layer (owner 2026-11-06). carried = the block "
        "this branch runs since P.17 (models/demos/moe_block: Python ProgramDescriptor ops, the routed experts' gate / "
        "up weights pushed by the DRAM cores' RISCs, DRISC; tt/moe_block_adapter.py). main = Marko Staletovic's "
        "reworked block from mstaletovic/moe-block-main @ 0c0bbe59d98 as a separate copy (models/demos/moe_block_main "
        "on the C++ ops ttnn.bringup.moe_block_main: the gate/up cores read their own weights, no DRISC, which the "
        "serving framework's prefill runner also uses; tt/moe_block_main_adapter.py): [N, K] expert tiles "
        "(weights_nk), the core cap (MAX_WORKER_CORES), COMBINE_SNAP, the shared expert at LoFi with GEMM_INPUTS' "
        "bfloat8_b x / h inside the fused head (P.37: MoEDtypes.shared_activations, the head's xq), SE_PACK_PRECISE "
        "(P.37: shared_pack_precise), NORM_INTO_MOE (P.37: ffn_norm writes the block's x and the head's bfp8 xq), "
        "DECODER_SKIP=replay128 (P.37: at_chunk, the tail chunk's own block, routed weights shared), OWN_ROWS through a "
        "TP all-to-all into its head and a local tail; not (owner, P.37 out of scope) the carried block's prepared / "
        "HOST_ALLOC hooks, EXPERTS_IMPL=bfp8_down4; not MOE_HEAD=ops (no ops head on the main ops). "
        "Its routed weights are laid out from the checkpoint (cached beside the carried block's: "
        "<expert cache>.moe_main.<plan>.{w_gu,w_d}.tensorbin). "
        "block (owner 2026-11-18, the default) = Marko's block as merged in his stack (mstaletovic/moe-block-65124-"
        "split-rows + moe-block-int32-snap: models/demos/moe_block/tt/moe_block.py MoEBlock - moe_head, sparse "
        "dispatch, routed experts + combine, moe_tail) on this branch's fork of its ops ttnn.bringup.moe_block "
        "(ttnn/ttnn/bringup/moe_block_ttnn; tt/moe_block_v2_adapter.py): weights_nk, the core cap, EXPERT_X_PIECES and "
        "OWN_ROWS / FFN_FEED / LEAN_PY / replay128 as main; its combine's int32 snap (q 2^-15, order-free to 65536) "
        "instead of COMBINE_SPLIT; its args table instead of MESH_PROGRAMS' cached_slots; the shared expert's x / h in "
        "bf16 (no shared_activations / SE_PACK_PRECISE, no xq twin for NORM_INTO_MOE); the fabric payload by "
        "MOE_BLOCK_SPLIT_ROWS. Its routed weights: the main block's cache files where its flat plan lays them out the "
        "same, else <expert cache>.moe_blk.<plan>.{w_gu,w_d}.tensorbin",
    ),
    "MOE_BLOCK_SPLIT_ROWS": Setting(
        "on",
        ("off", "on"),
        "MOE_BLOCK_SRC=block only (owner 2026-11-18: a smaller fabric packet against the intermittent device hangs; "
        "Marko's MOE_BLOCK_SPLIT_ROWS=1, tt-metal#64573). on = the mesh opens with a fabric payload of 6208 B "
        "(tt/weighted_combine.fabric_payload): below a 10240 B token row + its 32 B trailer, so the block's dispatch "
        "and combine send each row as two packets (the ops read the payload the mesh opened with). off = 10880 B, a "
        "row a packet, as MOE_BLOCK_SRC=main / carried",
    ),
    "MOE_DOWN_BANKS": Setting(
        "rotate",
        ("rotate", "nearest"),
        "P1.7 (overseer OV-96, 2026-12-01): MOE_BLOCK_SRC=block, the routed experts' down weights in DRAM "
        "(ttnn.bringup.moe_block FlatLayoutOptions.down_banks_nearest). rotate = core d's block k in bank (d + k) % 8, "
        "the layout before main #67450 (every cached .moe_blk file is laid out so). nearest = main #67450's: each "
        "down core's blocks on its nearest bank(s) (fewer NOC0 hops a block; values identical) - a new weight layout, "
        "so every layer's cache is rebuilt (~2.7 min and ~7.6 GB a layer): owner decision",
    ),
    "MESH_PROGRAMS": Setting(
        "on",
        ("legacy", "on"),
        "P.63 (owner 2026-11-14: fewer host us a MoE call): how a program-cache hit of the fused head and of "
        "routed_experts_combine re-patches its 32 per-chip programs (OWN_ROWS path). legacy = a GetRuntimeArgs lookup "
        "(the kernel found in the program's maps, a shared_ptr copy) for every moved address arg of every chip: "
        "measured ~245 us of a ~470 us combine call (the flat expert's 766 args a chip) and ~117 us of a ~350 us head "
        "call (P.63 probe, 8x4). on = each program keeps a pointer to each patched arg's runtime-args record, filled "
        "on its first hit (fork option cached_slots): the same values written, no lookups. Not a single mesh program: "
        "the probe found the per-program patch loop, not the per-device dispatch, to be what a mesh program would "
        "remove (DS41-263). Host only: outputs bit-identical",
    ),
    "ATTN_FUSE": Setting(
        "on",
        ("legacy", "on"),
        "P.64 (owner 2026-11-14: fewer host calls, attention-side small ops): the window write of every layer "
        "(WINDOW_KV_FORMAT=bf16_tiles with WINDOW_KV_KEEP=snapshot128 / ring / none, more than one chip; "
        "tt/attention._window_region). legacy = the chip's own untilized rows written by ttnn.experimental.slice_write "
        "into the region, the ring's 2-4 pieces each by ttnn.slice + ttnn.experimental.slice_write, then the neighbour "
        "send (tt/window_send.WindowSend, prepared): 9 launches a layer with the untilize. on = the region rows and "
        "the ring pieces copied by a second kernel (NCRISC of the send core, COPY_CORES=1) in the send's own prepared "
        "program, the ring pieces as per-call values, the send reading the carry from the untilized rows "
        "(WindowSend.fused): 2 launches a layer, -280 a chunk on 8x4. Data movement only: outputs bit-identical",
    ),
    "CHEAP_CCL": Setting(
        "on",
        ("legacy", "on"),
        "P.65 (owner 2026-11-14: fewer host calls; OV-45): the served window snapshot of every layer "
        "(WINDOW_KV_KEEP=snapshot128, more than one chip; tt/attention.TtWindowCache.write_snapshot). legacy = every "
        "chip's whole 192-row ring gathered over the mesh (two high_bw_all_gathers, TP then SP, ~6 MB into each chip), "
        "the owner's rows sliced and concatenated, then ttnn.bringup.update_padded_kv_cache: 4-6 launches a layer. "
        "on = one prepared program (tt/snapshot_send.SnapshotSend): each chip copies the blocks it holds, the owner "
        "chip's 128 rows go to every chip's slab over a broadcast tree of 1-hop fabric unicasts (the owner's column, "
        "then each row); 1 launch a layer, no gather buffer. Data movement only: outputs bit-identical. FIX.32 (DS41-277): "
        "its prepared programs are keyed by block pattern AND the ring's / slab's geometry (a program built for a "
        "1-batch slab wrote every engine slab's snapshot into batch 0)",
    ),
    "LEAN_PY": Setting(
        "on",
        ("legacy", "on"),
        "P.66 (owner 2026-11-14: fewer host calls, one change per run): the per-layer Python glue in tt/ trimmed "
        "(tt/lean.py). legacy = the glue as before P.66. on = the same ops in the same order with less host work "
        "around them (the block's step wrappers built once per layer instead of every call, no per-call dict / set / "
        "closure building, fewer pybind queries before a free, constant per-call lookups hoisted to load time). Host "
        "only: outputs bit-identical",
    ),
    "EXPERT_X_PIECES": Setting(
        "min8k",
        ("legacy", "min8k"),
        "P.59 (owner 2026-11-14; re-measured on the rebased block by P1.7: -15 / -11 / -10 % of the flat op at "
        "256 / 512 / 1024 tokens an expert, bit-identical): the flat routed expert's x snake "
        "cut-through pieces (ttnn.bringup.moe_block / moe_block_main FlatLayoutOptions.x_min_piece_bytes, "
        "flat_routed_expert_program_factory.cpp). legacy = the source's choice (4 pieces whenever the x block splits "
        "into 4 16-byte-aligned pieces; 64-row sub-blocks: 4 x 4352 B). min8k = Marko Staletovic's 1e2ab798da1 "
        "(x-pieces hunk only): the most of 4 / 2 / 1 pieces of at least 8 KB each (64-row sub-blocks: 2 x 8704 B; "
        "128-row: still 4). Same math, only the forwarding granularity: outputs bit-identical. His one-chip "
        "benchmark (12 experts x M tokens): M 256 946 -> 744 us, 2048 6034 -> 5026; M 64 unchanged",
    ),
    "TAIL_A2A_PREPARED": Setting(
        "off",
        ("off",),
        "RETIRED (P1.8, OWNER 2026-12-01: the prepared-program mechanism is removed; only off remains). P.2 (galaxy 8x4, owner focus: host time per chunk): MOE_IMPL=block, MOE_TAIL=fused only. on = the fused tail's "
        "(TailA2A, models/demos/moe_block/tt/tail_a2a.py) cached descriptors, one per (y, se, out) addresses, are each "
        "prepared once (ttnn.bringup.prepare_program, MoEOptions.tail_prepared) and dispatched with "
        "ttnn.bringup.run_prepared: no per-call hashing of the inline kernel sources, no runtime argument re-applied "
        "over 32 chips' programs (was ~1.05 ms host a call, 40 a chunk). off = ttnn.generic_op on the cached descriptor "
        "(the path before P.2). Same programs, same runtime arguments: device time and results unchanged",
    ),
    # ---- mHC (tt/mhc.py, tt/residual.py)
    "RESIDUAL_MIX": Setting(
        "fused",
        ("fused", "addcmul"),
        "the mHC residual post * y + comb^T x (tt/residual.py): fused = ttnn.bringup.mhc_post in one program; addcmul "
        "= per output stream multiply + 4 x addcmul; both fp32 on the SFPU",
    ),
    "MHC_FUSED": Setting(
        "on",
        ("on", "off"),
        "the mHC chain of the all-device model (tt/model.py; P.14, owner comparison). on = fewer passes over the fp32 "
        "streams: each hc step computes its coefficients AND collapses the streams with the pending / previous pre in "
        "ONE ttnn.bringup.mhc_pre_xing(collapse_pre=) program (attn_collapse / ffn_collapse do no work; the block "
        "boundary carries the whole [S/SP, 24] mixes as the pending pre); the residuals (ttnn.bringup.mhc_post "
        "stats_weight=) also emit the next hc step's partial row (sum of squares + the chip's hc_fn slice), so that hc "
        "step reads no streams before its exchange; the final collapse is mhc_pre_xing(coefficients_given=True); the "
        "engram add's partials come from one mhc_pre_xing_pack(engram=) pass and its add is mhc_post with an "
        "identity comb. off = the P.13 chain (matmul + pack per hc step, the multiply / addcmul collapses, the "
        "engram op chains)",
    ),
    "POST_COLLAPSE": Setting(
        "on",
        ("on", "off"),
        "P.34 (owner 2026-11-06, mHC study opportunity #1; needs MHC_FUSED=on, BF16_ACTIVATIONS=on, OWN_ROWS=on, "
        "HC_SINKHORN=sfpu_fp32). on = a residual whose mhc_post already emits the next hc step's row (attn_residual "
        "for ffn_hc, ffn_residual for the next layer's attn_hc, the engram add for its layer's attn_hc) also writes that "
        "step's inputs in the same pass (fork option mhc_post collapse_pre): y = sum_k pre_k X'_k of the bf16 X' it "
        "just wrote (pre = the residual's own mixes columns 0..3, DS41-3) and, on each row's root after the partials' "
        "sum, the step's hc (DeepSeek's coefficients + Sinkhorn); the hc step then runs no mhc_pre_xing (one program "
        "and a 4 x H stream re-read fewer a call). Bit-identical to off (the same SFPU code and bf16 rounding points). "
        "Layer 0's attn_hc and the hc steps after a layer the model does not run keep their mhc_pre_xing. off = the "
        "P.23 path (mhc_post stats row + mhc_pre_xing(collapse_pre=) a hc step)",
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
        "Layer 0's attn_hc and any hc step that keeps mhc_pre_xing keep their rms_norm. off = the P.34 path",
    ),
    "MHC_POST_FAST": Setting(
        True,
        (True, False),
        "P.83 (OWNER 2026-11-19: mhc_post to its DRAM roofline). True = every mhc_post(collapse_pre=) call (the "
        "residual passes with POST_COLLAPSE, NORM_IN_MHC, FFN_FEED) runs the fork's pipelined program (fast=True): "
        "the columns stream in a NoC transaction id each (2 in flight a core) and the compute starts on the first, "
        "X' goes out a column at a time, each W block leaves DRAM once (one unit a core: the block's 5 cores read a "
        "fifth each and forward it through L1; 12.8 -> 2.6 MB a call), the coefficient / pre-block tiles are built on "
        "the SFPU (lane broadcast; the BRISC build took 30-37 us), the sum-of-squares tile is folded 32 -> 8 columns "
        "before its transpose (DS41-222), and the feed's port reads keep 12 packets in flight. Op probe (8x4, "
        "[160, 5120] a chip, slowest chip): ffn_residual's call 137.6 -> 110.8 us, attn_residual's (with the feed) "
        "179.7 -> 141.0 us. X', y, the feed bit-identical; stats column 24 (sum x'^2) in another fp32 order (rel "
        "<= 1e-5), so the hc within 2.4e-7. False = the P.36 program",
    ),
    "MHC_POST_V2_SINGLE": Setting(
        True,
        (True, False),
        "FIX.45 (overseer): default True, v2 on single requests too: the cross-branch single-request records stay "
        "bit-identical to model_bringup's (mb_p1_8192 and mb_p1_5120, results/P1.2_cross_branch.md); False = the P1.2 "
        "path, kept selectable. "
        "P1.2 (OWNER 2026-11-30 Phase 1: the single-request path runs model_bringup's programs; read per call). With "
        "MHC_POST_V2=True: False = v2 on a packed chunk only (tt/page_copy.packed_now), a single-request chunk runs the "
        "P.83 fast program as model_bringup does (it has no v2); True = v2 on every chunk (the path before P1.2; v2 is "
        "bit-identical to fast per op, tests/test_mhc_post_v2.py)",
    ),
    "MHC_POST_V2": Setting(
        True,
        (True, False),
        "PB.8 (OWNER 2026-11-20: two ideas from a colleague's mhc_post op in OUR fork + the hc transposes). True = every "
        "mhc_post(collapse_pre=, fast=True) call also takes the fork's v2: (1) attn_residual's feed: the other TP chips' "
        "y tiles land straight in the port cores' L1 (cb_feed as the landing, one slot a packet; no y_output DRAM "
        "staging, no port DRAM re-read) when the landing fits the port; (2) with one unit a core (the 5120 own-rows "
        "split) a W block's RT cores sit in one grid column and each core's W share reaches the others in ONE NoC "
        "multicast (was RT - 1 unicasts, ~10 MB of L1-L1 traffic a call); (3) a root's hc row transposes run on its "
        "SFPU (lane mask + subvector rotation, exact) instead of BRISC word copies (6.4 + 5.4 us). Read per call (one "
        "load serves both values). Bit-identical to False. False = the P.83 program",
    ),
    "ATTN_ROOFLINE": Setting(
        True,
        (True, False),
        "P.81 (OWNER 2026-11-18: attention at its roofline). True = the attention's grouped wo_a ([1, G, rows, hpg 512] "
        "@ [1, G, hpg 512, rank] a chip) runs ttnn.bringup.grouped_matmul: one grid row a group (8 x 11 = 88 cores on "
        "the 8x4, <= MAX_WORKER_CORES), each core its own weight columns of one group, x multicast along the row, fp32 "
        "partials L1-accumulated (Float32 packer). The stock 2D program (fuse_batch False) splits only M over the grid "
        "rows: 55 cores at M = 160, compute-bound. Op probe (8x4, tests/perf/test_attn_proj_probe.py): 0.175 -> 0.133 "
        "ms a call, output bit-identical. Where the layout does not apply (more groups than grid rows) the stock call "
        "stays. False = the stock batched matmul (mm_configs WO_A)",
    ),
    "WOA_BANK": Setting(
        "on",
        ("off", "on"),
        "WA.3 (OWNER 2026-11-27, wo_a bank-local reads; WOA_BANK_DESIGN.md, results/WA.2_probe.md, WA.3_offon.md), "
        "read per call (CALL-TIME, bringup/hooks.py batch_call_settings / batch_call_apply). on = the attention's grouped "
        "wo_a (ATTN_ROOFLINE's ttnn.bringup.grouped_matmul) reads its weight from the per-bank copy (option w_layout, "
        "grouped_matmul_ttnn/bank.py: bank b = group b, each core's columns K-major in its own DRAM bank, one contiguous "
        "read a K block; WOA_BANK_SHAPE / _CORES / _ONE_GROUP, the per-row-count knobs mm_configs.WOA_BANK_KNOBS); the "
        "same tiles, K order (today's block_w, mm.gmm_knobs) and fidelity: off == on bit-identical. Op level (8x4, the "
        "matmul-capped 11 x 10 grid the bank cores must stay in: a packed chunk's wo_a runs in the gather-hide region's "
        "compute sub-device, DS41-382): 151.1 -> 130.3 us a call at 256 rows, 131.7 -> 114.2 at 160 rows, host a call = "
        "today's within noise (one kernel group, tests/woa/test_woa_layout_probe.py). off = today's interleaved weight. A layout this load did not upload "
        "(WOA_BANK_COPIES) raises, never a fallback. Default off until the owner accepts (brief)",
    ),
    "WOA_BANK_COPIES": Setting(
        "selected",
        ("selected", "both"),
        "WA.3 (OV-77, OWNER 2026-11-27), read at load. selected = upload only the wo_a copy of the layout WOA_BANK "
        "selects at load (serving, the shipped default: one copy, 35.65 MB a layer a chip); both = the interleaved AND "
        "the bank copy (+35.65 MB a layer a chip: 0.70 GiB for layers 0-20, 1.33 GiB for 40; fits the 1M packed budget, "
        "WOA_BANK_DESIGN.md section 4) so WOA_BANK switches per call in one load: only for the off / on A/B and tests. A "
        "held model switched to a layout it lacks gets that copy added between runs (bringup/hooks.batch_call_apply, "
        "tt/attention.woa_ensure: re-read from the checkpoint), never on the request path",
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
    "WOA_BANK_ONE_GROUP": Setting(
        True,
        (True, False),
        "WA.3 (OV-78), WOA_BANK=on: one kernel group for every core width (grouped_matmul one_group: the core's column "
        "tiles a runtime arg) instead of one a width. The 3- and 4-column cores of the 8 bands as two kernel groups "
        "were 24 core ranges against today's 2: run_prepared +23-45 us host a call; one group: 4 ranges, host a call "
        "= today's within noise (84.3 vs 80.2 us at 256 rows, 53.9 vs 51.2 at 160; two groups 113.1 / 73.7), device "
        "130.3 / 114.2 us (two groups 130.0 / 113.6)",
    ),
    "WQB_BANK": Setting(
        "on",
        ("off", "on"),
        "QB.1 (OWNER 2026-11-27, plan step 4: wq_b on the per-bank C++ grouped_matmul, G = 1; FIX.42's op probe, "
        "tests/woa/test_qbob_bank_probe.py, DS41-405), read per call (CALL-TIME, bringup/hooks.py batch_call_settings "
        "/ batch_call_apply). on = the attention's wq_b (ATTN_SP32_PROJ: [rows, 1280] @ [1280, 32768] bfp8 -> bf16, "
        "replicated) runs ttnn.bringup.grouped_matmul with a G = 1 bank layout (grouped_matmul_ttnn/bank.py: the 1024 "
        "column tiles split evenly over the 8 DRAM banks, each bank's columns over 11 cores next to it, K-major in its "
        "own bank, x multicast in each cluster; GMM_N_SUB DEST sub-blocks), layout and knobs by the load's rows a chip "
        "(tt/mm_configs.WQB_BANK_KNOBS: 256 rows rect 11 bw 4 depth 4, 160 rows row 11 bw 4 depth 3). Op level (8x4, "
        "the matmul-capped 11 x 10 grid): 238.8 -> 202.9 us a call at 256 rows, 195.6 -> 151.4 at 160; rel vs fp64 "
        "equal to the stock call's; NOT bit-identical to it (another K order, DS41-390: judged by the reference gate, "
        "repeats exact). off = today's interleaved weight through mm_configs (minimal / 1D). A layout this load did not "
        "upload (WQB_BANK_COPIES) raises, never a fallback. Default off until the owner accepts (brief)",
    ),
    "WQB_BANK_COPIES": Setting(
        "selected",
        ("selected", "both"),
        "QB.1 (as WOA_BANK_COPIES, OV-77), read at load. selected = upload only the wq_b copy of the layout WQB_BANK "
        "selects at load (serving, the shipped default: one copy, 42.5 MiB bfp8 a layer a chip); both = the interleaved "
        "AND the bank copy (+42.5 MiB a layer a chip) so WQB_BANK switches per call in one load: only for the off / on "
        "A/B and tests. A held model switched to a layout it lacks gets that copy added between runs "
        "(bringup/hooks.batch_call_apply, tt/attention.wqb_ensure: re-read from the checkpoint), never on the request "
        "path",
    ),
    "WO_A_GMM_BLOCK_W": Setting(
        4,
        (1, 2, 4, 8, 16, 32),
        "P.81, ATTN_ROOFLINE: K tiles a block of ttnn.bringup.grouped_matmul at the attention's wo_a. Op probe (8x4): "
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
        "P.36 (owner 2026-11-06, mHC study opportunity #2; needs NORM_IN_MHC's conditions, OWN_ROWS, MOE_IMPL=block "
        "with MOE_BLOCK_SRC=main and a mesh with >= 2 chips over TP). on = the attn_residual pass that writes ffn_norm's "
        "output (mhc_post collapse_pre + norm_weight) also writes the MoE head's input (the column split [S/SP, H/TP]) "
        "on every chip of the TP group: the own column block locally, the others over the fabric from port cores "
        "(fork option mhc_post feed_output: one port per direction and link in the grid cap's last cores, a ready "
        "fence and an arrival count on two global semaphores made at load, tt/ffn_feed.py); the MoE layer then runs no "
        "all_to_all_async_generic (40 a chunk fewer). Bit-identical to off (the same bf16 values, moved). The carried "
        "block (MOE_BLOCK_SRC=carried) and the main block's token-loop / padded path fall back to off. off = the P.35 "
        "path (the TP all-to-all in tt/moe_block_main_adapter.py)",
    ),
    "FFN_FEED_LINKS": Setting(
        2,
        None,
        "P.36: fabric links per direction of FFN_FEED's port cores (2 ports a link: 4 cores of the 110-core cap at 2; "
        "the all-to-all it replaces used num_links=2)",
    ),
    "HC_SINKHORN": Setting(
        "sfpu_fp32",
        ("sfpu_fp32", "fpu"),
        "the mHC mixes after the axis-1 exchange (tt/mhc.py): rsqrt scale, split, sigmoids and Sinkhorn. sfpu_fp32 = "
        "ttnn.bringup.mhc_pre_xing(deepseek=True): one program, every step lane-wise fp32 on the SFPU (accurate exp, "
        "Newton reciprocal / rsqrt). fpu = the composed rsqrt chain + ttnn.experimental.deepseek_prefill."
        "mhc_split_sinkhorn, whose FPU steps read fp32 at TF32 (K-20, DS41-40). Measured FIX.4 overseer.1 (golden "
        "inputs, 2x2, 1024 rows per chip, FP32_WEIGHT_ROUND=srca; L0 attn / L0 ffn / L1 attn / L1 ffn / L2 attn): "
        "Sinkhorn alone vs a CPU fp32 Sinkhorn on the device's mixes sfpu_fp32 rel 6.5e-8..7.6e-8, fpu 5.9e-4.."
        "1.2e-3; whole step vs the CPU step sfpu_fp32 1.07e-5 / 4.44e-5 / 6.02e-5 / 6.58e-5 / 5.88e-5 = 0.61 / 0.60 / "
        "0.31 / 0.46 / 0.29 x the noise floor (gate limit / 2; the own-floor column bias left is hc_fn's rounding, "
        "DS41-43, owner waiver), fpu 5.94e-4 / 1.19e-3 / 6.45e-4 / 7.58e-4 / 7.44e-4 = 34 / 16 / 3.3 / 5.4 / 3.7 x; "
        "time (wall, 20 synced calls) rsqrt + Sinkhorn sfpu_fp32 0.030-0.035 ms, fpu 0.448-0.455 ms; whole step "
        "0.409-0.413 vs 0.764-0.805 ms; per layer per chunk (attn_hc + ffn_hc) 0.82 vs 1.56 ms",
    ),
    "CCL_IMPL": Setting(
        "fabric_bf16",
        ("stock", "fabric", "fabric_bf16"),
        "the cross-chip collectives (tt/ccl.py, P.5): stock = ttnn.all_gather, and the exact TP partial sums (ATTN_O_SUM "
        "/ EXPERTS_SUM / HC_TP_SUM gather_add) as all_gather + SFPU ttnn.add (+ mesh_partition for the hidden-split "
        "ones); fabric = the fabric collectives: every all_gather whose contract fits on stock ttnn."
        "experimental.high_bw_all_gather (the program of the retired fork ttnn.bringup.fabric_all_gather, #61387), "
        "the hidden-split sums as ONE ttnn.bringup.fabric_reduce_scatter(dim=3, exact_fp32_add=True) "
        "each, the replicated ones (HC_TP_SUM: tp_sum) as fabric_reduce_scatter(dim=2, exact) + high_bw_all_gather; "
        "every add one exact fp32 rounding on the SFPU (TP = 2: bit-identical to stock). The head <-> seq all_to_all "
        "stays stock (no fork). stock and fabric: the same numerics. fabric_bf16 (P.6, owner comparison: Marko Staletovic's "
        "GLM-5.3 choice, GLM_SCATTER_OP=fabric_bf16) = fabric, but the reduce-scattered TP partial sums (sum_cols: "
        "ATTN_O_SUM / EXPERTS_SUM; tp_sum: HC_TP_SUM's tile-aligned ones) typecast to bf16, reduced by "
        "fabric_reduce_scatter's default FPU add, tp_sum's row gather in bf16, then typecast back to fp32: lossy, a "
        "precision switch (exact: fabric); the norm / engram-gate sums the fork does not take stay exact fp32. "
        "The producers of the big partials (attention wo_b, moe_add, q_a; tt/ccl.py:partial_dtype) write them in bf16 "
        "directly: a separate fp32 -> bf16 typecast ([1024, 5120] 0.071 ms) costs more than the bf16 RS saves "
        "(DS41-67). P.6, 2x2, chunk 53248-55296, plain profile: device total 639.62 vs fabric 641.23 (P.5; the "
        "typecast-both-ways version 642.09); ladder last worst layer L03 0.99674 vs 0.99681, state min 0.99776",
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
    "HC_TP_SUM": Setting(
        "gather_add",
        ("gather_add", "all_reduce"),
        "the [S/SP, 32] mHC partial-row exchange over axis 1: gather_add = all_gather + SFPU ttnn.add (exact fp32, "
        "K-30); all_reduce = one CCL whose FPU add reads fp32 at about TF32",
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
    "ENGRAM_HUGEPAGES": Setting(
        "off",
        ("off", "on"),
        "FIX.10 (DS41-133): MADV_HUGEPAGE on the resident engram rows (ENGRAM_TABLE=resident). The Galaxy host's THP "
        "defrag is 'madvise', so every 2 MB fault of a MADV_HUGEPAGE region compacts memory in the faulting thread. "
        "Both bfp8 tables, page cache full of the weight cache, the thread fix in: on = 171 s build (layer 14 alone 130 s, "
        "sys 1480 s, compact_stall 125k, 22k fallbacks to 4 KB anyway) and direct reclaim dropped 95 GB of the page "
        "cache (the weight cache the load reads next); off = 74 s, no compaction, page cache kept. on gathers faster: "
        "hash + gather + TILE bytes of a 5120-token chunk 6.3 vs 8.5 ms a layer (8 threads; ~4 ms a chunk on the host "
        "for both layers, off the critical path with ENGRAM_ASYNC). Default off (no load time)",
    ),
    "ENGRAM_BUILD": Setting(
        "background",
        ("background", "load"),
        "FIX.10: when ENGRAM_TABLE=resident builds its tables. background = on one thread started when the model's "
        "engram layers are created (before the decoder layers load), so the ~74 s build (2 x 104 GB read at ~2.7 GB/s and "
        "packed by numba, nogil) overlaps the weight load; the first chunk's begin_chunk waits for whatever is left. "
        "load = in the constructor, blocking (the path before FIX.10). Same bytes either way",
    ),
    "ENGRAM_ROWS": Setting(
        "bfp8",
        ("bf16", "bfp8"),
        "the engram rows' format from the host to engram_kv's matmul. bf16 = exact (e4m3 x 2^k; the host converts "
        "8-bit -> fp32 -> bf16, 2 B a value); bfp8 = bfloat8_b packed from the table's bytes by integer operations "
        "only (tt/engram_bfp8.py, byte-equal to ttnn's packer; 1.0625 B a value), wrapped per mesh row without a "
        "float conversion and read by the matmul as sent. bfp8 is lossy: on 1M table rows a layer it changes 10 % "
        "of the values (1 % to 0), rel 3.5e-3, and the wkv output by rel 3.5e-3, where DeepSeek's own fp8 re-quant "
        "of the rows changes none (today's device engram_kv: rel 4.1e-3 from the bfp8 weights); 2x2 ladder bf16 vs bfp8: "
        "every metric within 1.3 %. Host 8 ms pack + 7 ms tiling vs bf16's ~40 ms. Default bfp8 (owner 2026-10-28; "
        "the Galaxy 40-layer ladder + K.1 is the confirmation)",
    ),
    "ENGRAM_ASYNC": Setting(
        "on",
        ("on", "off"),
        "P.6 (owner 2026-10-28): when begin_chunk does the engram layers' host work (hash, lookup, pack, upload). on = "
        "begin_chunk allocates each engram layer's device rows on the main thread (same allocation order as off), "
        "computes the new tails (3 ids) and returns; one worker thread then fills them, layer 1 first (hash, lookup + "
        "pack, wrap into host shards, the upload: copy_host_to_device_tensor, GIL released) while the main thread "
        "dispatches embed, layer 0, ...; take_engram_rows(i) waits for layer i's job just before its engram op. The write "
        "goes into CQ 0 (the harness and tt-d-gen open one CQ; MeshDevice has no Python CQ count), which is in order, "
        "so it lands before layer i's ops, enqueued after the wait. Same bytes as off "
        "(tests/test_engram_bfp8.py, test_engram_table_modes.py; tt/perf_engram_async.py compares the device bytes). "
        "off = today's path: both layers' hash + lookup + pack + upload on the main thread before embed",
    ),
    "ENGRAM_GATHER_THREADS": Setting(
        8,
        None,
        "Python threads the engram row gather is split over (torch indexing releases the GIL). QB: cold random 1 / 8 "
        "/ 32 threads 1265 / 424 / 484 ms; mmap hot 1 / 8 threads 10 / 19 ms; resident 1 / 8 threads 11-15 / 9-13 ms "
        "(torch intra-op 16 / 8 threads). Default 8: the cold gather (owner 2026-10-28); also the bfp8 pack's threads",
    ),
    "ENGRAM_DEVICE_TABLES": Setting(
        "off",
        ("off", "on"),
        "P.87 (owner 2026-11-19): load time. on = upload the engram tables to the mesh (6.6 GB a chip on 8x4, ~6 min) even "
        "when ENGRAM_DEVICE is off, so ENGRAM_DEVICE can be flipped per chunk in one load (an A/B). off = the tables "
        "are uploaded only when ENGRAM_DEVICE=on at load",
    ),
    "ENGRAM_DEVICE": Setting(
        "off",  # owner 2026-11-19: kept behind the switch (device path -2.7 ms serving, 6.6 GB a chip, ~6 min upload)
        ("on", "off"),
        "P.87 (OWNER 2026-11-19): where the engram lookup runs; read per chunk (a call-time switch: both paths exist "
        "in one load, the device tables are uploaded at load whenever they fit, ENGRAM_DEVICE_MAX_GB). on = the "
        "tables sharded over the chips by row ranges (packed bfloat8_b rows, tt/engram_device.py), the n-gram hash "
        "from the engine's device ids and the slot's device id history, the rows gathered on their chips and sent "
        "over the fabric to the chips that own the tokens, tiled there: one prepared program at begin_chunk; the "
        "embedding reads the program's natural-order device ids (no id readback, no host table, no row upload). "
        "Rows bit-identical to off. off = the host path (adapter._host_ids readback, host hash and gather, upload; "
        "ENGRAM_ASYNC / HOST_HIDE). A mesh whose tables do not fit runs off",
    ),
    "ENGRAM_DEVICE_LINKS": Setting(
        2,
        None,
        "P.87: fabric links a direction the device engram exchange sends on (a sender core each; the direction's "
        "destinations taken in turn). 8x4: 1 link 1.23 ms a lookup",
    ),
    "P87_DIAG": Setting(
        0,
        (0, 1, 2),
        "diagnostic (P.87 timing split of the device engram lookup, never a shipped path; tt/engram_device._defines): "
        "0 = the lookup, 1 = no row reads / sends, 2 = row reads, no sends. Default 0",
    ),
    "ENGRAM_DEVICE_MAX_GB": Setting(
        8.0,
        None,
        "P.87: the most DRAM a chip may give the device engram tables (GB, both layers); 8x4: 6.6 GB (fits); 4x4 13.3, "
        "2x4 26.5, 2x2 53 GB (do not fit: ENGRAM_DEVICE=on runs the host path there)",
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
        "packer (ttnn.bringup.ckv_bfp4: SFPU round to nearest even, byte-equal to the host packer; the packer alone "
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
        "chunk S] window region as bfloat8_b blocks of 32 consecutive rows a page (ttnn.bringup.ckv_bfp4 dtype=bfloat8_b "
        "blocks=True: SFPU round to nearest even), read by the sdpa fork as kv_window (compressed layers, CKV_FORMAT="
        "bfp4_rows) or kv_format ROW_BFP8 (window-only layers), two NoC reads a block: 3-4x closer to native than the "
        "reference's e4m3 (lowbit_derisk/LOWBIT_PHASE1.md), sparse_sdpa -4 % compressed / -17 % window-only layers on one "
        "card. The served 0_window_kv cache stays bf16 (contract unchanged; temporary, owner 2026-10-29 13:25). bf16 = "
        "the bf16 row table (the path before). bfp8_tiles (P.18, owner 2026-10-30 A12, the default; needs CKV_FORMAT="
        "bfp4_rows, STATIC_TABLES=on and more than one chip): each chip's OWN window region, [carry 128 | its q_rows "
        "query rows] (8x4: 288 rows, 9 tile rows), per layer, as bfloat8_b tile rows (the same 32-row pages, 16-value "
        "exponent groups and nearest-even rounding as bfp8_blocks: the same values): the chip rounds only its own rows "
        "(ttnn.bringup.ckv_bfp4 into region rows 128..), the carry (the previous chip's last 128 rows) comes by ONE "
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
        "bfloat4_b (ttnn.bringup.bfp_round, nearest even) and the ring's key buffer bfloat4_b (ring_indexer_score_dsa "
        "reads them through the unpacker): top-512 selection error 7.6-15.7 % vs the reference's own fp4 8.0-16.6 % "
        "(CPU, native goldens), 3.6x less ring traffic. The served index-key cache stays bf16. bf16 = the path before. "
        "bfp8 (P.40, owner A/B 2026-11-07; the default stays bfp4 until the owner decides): the same slab rounded to "
        "bfloat8_b instead (ttnn.bringup.bfp_round, nearest even) and the ring's key buffer bfloat8_b, read by "
        "ring_indexer_score_dsa through the unpacker as bfp4 is; the query keeps INDEX_Q_FORMAT. The served keys "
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
        "ttnn.bringup.pack_fp8_rows (zeroed pad rows stay all zero), and served also under the re-index layers that "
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
        "copy): each chunk's new keys rounded once to it (ttnn.bringup.bfp_round, nearest even) and written in place "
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
        "each chunk (ttnn.bringup.unpack_fp8_rows: e4m3 x scale, nearest even onto bfloat8_b) into a persistent "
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
        "bfloat4_b (ttnn.bringup.bfp_round, nearest even) before the score. bf16 = the path before",
    ),
    "INDEX_TOPK_OP": Setting(
        "fork",
        ("fork", "stock"),
        "the indexers' top-k op (DS41-151, owner 2026-10-29: a fork, the stock op untouched): fork = "
        "ttnn.bringup.topk_large_indices, upstream's split LLK (#62035 / #62488 / #62411) plus the K' 512 port of the "
        "split segmented body, in the fork with its own LLK copy (index top-k 512 over 27648 keys 596 -> 337 us, over "
        "262144 2258 -> 954 us on one p150b; candidate k 2048 182 -> 138 us). stock = "
        "ttnn.experimental.topk_large_indices (the path before)",
    ),
    "INDEXER_BLOCK_SELECT": Setting(
        "on",
        ("on", "off"),
        "PB.BM (OWNER 2026-11-21), read per call (CALL-TIME, listed in bringup/hooks.py batch_call_settings and "
        "refreshed in batch_call_apply). The plain indexers' top-512 (enc_source layers: TtIndexer; not the candidate "
        "source, whose block maxes are pinned, nor the re-index layers, whose scores are biased) by EXACT block-max "
        "pre-selection: the score op's writer also writes each query's max over every 8 keys (block_max_out), "
        "ttnn.bringup.block_max_bf16 folds them to blocks of 32 (bf16), the top-512 blocks by max "
        "(topk_large_indices), their 512 x 32 scores (ttnn.bringup.block_gather), the top-512 of those, back to key ids "
        "(ttnn.bringup.block_keys). The top-512 keys always lie in the top-512 blocks by max, so the selected SET is "
        "the plain top-k's up to ties at the 512th value (which the plain op leaves undefined too); the order of tied "
        "keys may differ. Taken when the chunk's key count is >= INDEXER_BLOCK_SELECT_MIN (a host decision on the "
        "length; both paths' programs depend on shapes only and runtime.compile warms both). off = the plain "
        "top-k over every visible key (the path before)",
    ),
    "INDEXER_BMAX_COMPUTE": Setting(
        "on",
        ("on", "off"),
        "PB.FBM (OWNER 2026-11-22), read per call (CALL-TIME, bringup/hooks.py batch_call_settings / batch_call_apply). "
        "INDEXER_BLOCK_SELECT's block maxes: on = the score op's COMPUTE kernel max-reduces each score tile's rows on "
        "the FPU (one block = one 32-key tile; ring_indexer_score_dsa block_max_compute: a strip-major bf16 tensor, one "
        "64-byte write a tile) and ttnn.bringup.block_max_bf16(strip_major=True) transposes it to "
        "[Sq, NB]; off = the score's writer core computes the max of every 8 keys (one RISC-V compare a score, fp32 "
        "[Sq, T / 8]) and block_max_bf16 folds 4 of them (PB.BM, the path before). Same bf16 maxima (exact)",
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
    "CKV_BFP4_PREPARED": Setting(
        "off",
        ("off",),
        "RETIRED (P1.8, OWNER 2026-12-01: the prepared-program mechanism is removed; the forks' prepared option is "
        "ignored; only off remains; ckv_bfp4 / bfp_round run on no shipped path). P.7 (galaxy 8x4, owner focus: host time per chunk; DS41-135): on = ttnn.bringup.ckv_bfp4 (CKV_FORMAT=bfp4_rows, "
        "tt/compressor.AttnTable.append_tiles; WINDOW_KV_FORMAT=bfp8_blocks, tt/attention._put_blocks) and "
        "ttnn.bringup.bfp_round (INDEX_K_FORMAT / INDEX_Q_FORMAT=bfp4, tt/indexer.py) build their program once per "
        "(mesh, n, rounded) and dispatch it as a "
        "prepared program (fork option prepared=True: ttnn.bringup.prepare_program with row0 as a value slot, "
        "run_prepared each call). off = a fresh ProgramDescriptor through ttnn.generic_op every call (the path before "
        "P.7). Same program, same runtime arguments, same bytes",
    ),
    "LOWBIT_HOST": Setting(
        "on",
        ("on", "off"),
        "P.12 (galaxy 8x4, owner 2026-10-29 19:00: the host time of FIX.14's low-bit writes, DS41-142): on = the window "
        "blocks' carry and chunk rows in ONE ttnn.bringup.ckv_bfp4 call a layer (fork option prefix: [carry | chunk] "
        "at row0 0; tt/attention._put_blocks) and that call and ttnn.bringup.bfp_round (tt/indexer.py, index query and "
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
    "ATTN_SP32_PROJ": Setting(
        "on",
        ("on", "off"),
        "P.9 (galaxy 8x4, owner decision 2026-10-29, option B of the SP=32 study; ROPE_IMPL=on only): on = the "
        "attention projections run on the chip's own S/(SP TP) query rows with full weights (tt/attention.py "
        "TtWindowAttention.sp32): wq_b, wo_a, wo_b replicated (bfp8, + ~80 MiB a layer a chip on 8x4); q_resid "
        "mesh_partition'ed to the chip's rows, wq_b writes all heads of those rows (no head -> seq all_to_all before "
        "sparse_sdpa), RoPE / inverse RoPE with the chip's cos / sin rows (RopeTable.rows(tp_split=True)), wo_a all "
        "groups, wo_b full, then ONE all_to_all [rows, H] -> [S/SP, H/TP] (the residual layout) in place of the seq -> "
        "head all_to_all + the wo_b TP reduce-scatter (no bf16 TP partial sum). off = heads split over TP with the two "
        "head <-> seq all_to_all and the wo_b reduce-scatter (the path before P.9)",
    ),
    "ATTN_SP32": Setting(
        "on",
        ("on", "off"),
        "P.10 (galaxy 8x4, owner decision 2026-10-29, option A of the SP=32 study, on top of ATTN_SP32_PROJ=on; needs "
        "ROPE_IMPL=on and NORM_IMPL=on, else off): on = the rest of attention on the chip's own S/(SP TP) rows "
        "(tt/model.py TtDS41Block.sp32): ONE all_to_all of attn_in [S/SP, H/TP] -> [S/(SP TP), H] over TP, attn_norm "
        "a local whole-row norm (no statistics gather), [wq_a | wkv] replicated (one matmul, full K in fp32 DEST, no "
        "q_a TP sum), q_norm / kv_norm / RoPE on the chip's rows only (no 4x redundant copies), the window KV gathered "
        "over TP then SP, the compressor's [wkv | wgate] replicated (its TP sum replaced by one all_gather of the "
        "chip's rows), the indexer's weights_proj replicated (no TP sum of the gates); + ~0.3 GiB a chip. off = "
        "attn_norm / q_a / kv / compressor / gates hidden-split with their TP sums (the path before P.10)",
    ),
    "OWN_ROWS": Setting(
        "on",
        ("on", "off"),
        "P.23 (galaxy 8x4, owner pick 2026-10-31, opportunity #1; needs ATTN_SP32=on, MHC_FUSED=on, GLUE_FOLD=on, "
        "MOE_IMPL=block with MOE_HEAD=fused, else off): on = the residual / mHC streams rest on each chip's own "
        "S/(SP TP) rows with the whole hidden, [1, 1, S/(SP TP), 4 x H] (tt/model.py): attn_hc / ffn_hc read the whole "
        "hc_fn (replicated) and need no partial-row gather over TP; attn_norm and ffn_norm are local whole-row norms (no "
        "cols -> rows all_to_all, no statistics gather, no stats-only norm call); the attention returns its own rows "
        "(no exit all_to_all); the engram projection's columns are arranged so ONE all_to_all of its [S/SP, 5 H/TP] "
        "output lands the chip's own rows of [key 0..3 | value] and the engram gates need no TP sum; the block MoE runs "
        "with MoEOptions(residual='owners'): the fused head's x arrives through one TP all_to_all straight into its x "
        "buffer (owners_a2a_into_head), the fused tail is TailA2A's local mode (tilize + the shared expert's add, no "
        "all_to_all: the owner rows are this chip's rows); the embedding's rows go through one all_to_all a chunk; the "
        "final norm is local. The mHC / norm statistics are full-K fp32 sums instead of TP partials added in mesh "
        "order (no lowering). off = the column split [1, 1, S/SP, 4 x H/TP] (the path before P.23)",
    ),
    "ROPE_UNIFORM_PROGRAM": Setting(
        "on",
        ("on", "off"),
        "P.5 (galaxy 8x4, perf_proposals ROPE_UNIFORM_PROGRAM; takes effect with ROPE_IMPL=on): on = every RoPE site "
        "(tt/rope.rope_stock: attention q and inverse o, window kv, compressor ckv / k, indexer q; 136 calls a chunk on "
        "8x4) through the fork ttnn.bringup.rotary_embedding_indexed: ONE program for the whole mesh instead of one "
        "per chip (the stock op bakes my_sp_coord per coordinate; with per-chip pre-sliced cos / sin and "
        "kv_actual_global 0 every chip reads row 0, so the programs are identical; the fork's opt-in uniform option "
        "until P1.4, automatic since; since the P1.5c re-sync both the fork and the stock op take main #64703's chip "
        "table: one program a mesh either way, the fork keeps output_tensor / max_grid). Same kernels, same values. "
        "off = the stock ttnn.experimental.deepseek_prefill.rotary_embedding_indexed (the fork inside a gather-hide "
        "region, where only it takes a grid)",
    ),
    "ROPE_CHAINS": Setting(
        "on",
        ("on", "off"),
        "P.22 (galaxy 8x4, owner pick 2026-10-31, opportunities #2 and #4; ROPE_IMPL=on, ATTN_SP32_PROJ=on): on = the "
        "RoPE chains as single ops of the fork ttnn.bringup.rotary_embedding_indexed (chain options input_heads / "
        "output_layout / output_dtype / group_heads): the attention q reads each head straight from wq_b's [1, 1, S, "
        "H 512] TILE output and writes sparse_sdpa's ROW_MAJOR q (no nlp_create_q_heads_split, no untilize); the "
        "attention output reads sparse_sdpa's ROW_MAJOR output and writes wo_a's grouped bfloat8_b input (no "
        "to_layout, nlp_concat_heads or typecast); the indexer q reads wq_b's output and writes the bfloat4_b query "
        "rounded to nearest even (no split, no bfp_round). Same arithmetic, same bytes (fork tests "
        "tests/unit/test_chain.py, bit-identical on 8x4). off = split -> rope -> untilize, to_layout -> rope -> "
        "nlp_concat_heads -> typecast, split -> rope -> bfp_round (the path before P.22)",
    ),
    "PREPARED_ALL": Setting(
        "off",
        ("off",),
        "RETIRED (P1.8, OWNER 2026-12-01: the prepared-program mechanism and tt/prepared_tail.py are removed; only off remains: MOE_BLOCK_SRC=carried runs TailA2A's own address-keyed path). P.14 (galaxy 8x4, owner 2026-10-29 / OV-23: no Python-built op stays non-prepared). Census (warm chunks, 8x4): "
        "every Python-built program the model dispatches a chunk already goes through ttnn.bringup.run_prepared (fused "
        "head, fused tail, sparse_all_gather_2d, ckv_bfp4, bfp_round; no ttnn.generic_op call), the rest are C++ device "
        "ops (TTNN's program cache). on = the block MoE's fused tail (TailA2A, 40 calls a chunk) keyed on the tensors' "
        "shapes and memory configs, the y / se / out addresses patched per call (tt/prepared_tail.py "
        "ShapeKeyedTailA2A): one prepared program for all 40 layers whatever the allocator does (DS41-146: its "
        "address-keyed 16-entry cache rebuilt programs when a buffer moved, 22 -> 188 ms a chunk). off = TailA2A's "
        "address-keyed cache (the path before P.14). Same program, same runtime arguments, same bytes",
    ),
    "CKV_PACK_BEFORE_GATHER": Setting(
        "on",
        ("on", "off"),
        "P.11 (galaxy 8x4, owner 2026-10-29 13:35; CKV_FORMAT=bfp4_rows, and WINDOW_KV_FORMAT=bfp8_blocks for the "
        "window): on = each chip rounds + packs ITS OWN rows (the SP row's block) with ttnn.bringup.ckv_bfp4 (compact, "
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
        "output, ~35 us of host a call). on = the forks ttnn.bringup.rms_norm, mhc_pre_xing, mhc_post (stats variant) "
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
    "DEEP_LAYERS": Setting(
        "all",
        ("all", "tail"),
        "FIX.17 (owner 2026-10-31, best effort): all = every layer on every chunk (the default: the tt-d-gen contract "
        "and the bring-up tests need every layer's whole history). tail = the layers above the last KV / candidate "
        "source (21-39) are skipped on normal chunks; layer 20's output of the last two chunks is kept on the device "
        "(DS41DeviceState.deep_in) and, when the caller signals the prompt's end, TtDS41Model.tail_pass(state, end) "
        "runs them over the chunk(s) holding the last (n_deep + 1) x 127 + 1 = 2541 positions (one chunk, or two when "
        "the last chunk holds fewer), each layer's window carry as its cache holds it (zeros before the tail). Exact "
        "for the tail's rows; the deep layers' served window rows outside it are never written. Not for serving (the "
        "runner refuses it)",
    ),
    "DECODER_SKIP": Setting(
        "off",
        ("off", "exact", "replay128", "decode"),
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
        "the profile: last unset) run every layer, as off; BRINGUP_CHUNK_LAST=0 times the skipped chunk",
    ),
    "WINDOW_KV_KEEP": Setting(
        "snapshot128",
        ("snapshot128", "full", "ring", "none"),
        "P.32 (owner 2026-11-04 / 11-05, the memory half of DeepSeek-V4.1-Flash's bounded window, arXiv 2609.19969: "
        "SWA KV is not persisted; default full until the owner decides). What a slot keeps of every layer's window KV. "
        "full = every position of every layer (the served 0_window_kv cache, 1.25 GiB a chip a slot at 1M on 8x4; the "
        "path before P.32). ring = per slot and layer only the last 192 window rows (128 the window reads + 64, the "
        "server's kv_block_size: a follow-up starts at align_down(prev_end, 64), so its 128-row carry is still there), "
        "bf16 rows written in place as a ring (slot = position mod 192; tt/attention.WindowRing, 192 KiB a layer a chip); "
        "every window read (the 128-row carry, load_host / load_ring / to_host / ring_host) reads it; the compressed KV "
        "and index keys unchanged. none = no window rows kept between requests: one working ring a layer per model "
        "(not per slot) holds the running request's rows, readable only by the chunk right after (same slot, start = the "
        "last write's end); every follow-up and prefix hit replays. A start whose carry is not kept (another request's "
        "prefix, a resume older than the ring, a pulled-back chunk) has its window truncated there (TtWindowCache.truncate, "
        "start class 0) under DECODER_SKIP=exact / replay128 (the caller pulls back: exact >= 2688 tokens, replay128 128) "
        "and is refused (ValueError) under DECODER_SKIP=off, never computed from missing rows (a slot that never held a "
        "window row starts its window at the chunk: the timing harnesses). The serving runtime (tt/runners) refuses ring "
        "and none until tt-d-gen reads the ring (its 0_window_kv contract is every position). "
        "snapshot128 = P.42 (OWNER 2026-11-07, decode's review; the default): the model keeps ring's 192 rows a slot "
        "and layer for its own attention (every position up to the prompt's end attends normally), and serves a "
        "128-row snapshot per slot and layer (all layers) as 0_window_kv, tensor_type snapshot: position p at row "
        "p % 128, written only for p < cap = actual_end // KV_BLOCK_SIZE x KV_BLOCK_SIZE (P.49, DS41-219: decode's cap; "
        "decode receives [0, cap) of the history caches and replays [cap, prompt_len)); rows of no position < cap (a prompt shorter than 128 + 64) "
        "are zero. bf16 ROW_MAJOR 512 wide, 32-row records in one DRAM bank (4 records of 32 KiB a layer), the same bytes "
        "on every chip (one device group). Rewritten from the ring after the layer's window write on every chunk the "
        "caller does not mark not-last (begin_chunk last=False skips it; tt-d-gen's chunk header has no last flag, so "
        "the serving runtime writes it on every chunk and the snapshot is final at the last chunk's acks). Under "
        "DECODER_SKIP=exact / replay128 every layer's snapshot is written on the request's last chunk when "
        "SKIP_TAIL_START=cap (P.43; the decoder layers replay128 runs on its tail model from the tail's own window "
        "rows, truncated at the tail's start by design); SKIP_TAIL_START=end (P.42) writes none for those layers",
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
        "gives 0 both ways. Set it to the deployed worker's value",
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
        "lane's history, the indexer ring once per segment with ring_indexer_score_dsa's natural_query_lane); off = "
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
        "(ring_indexer_score_dsa lane_own_extent), not every buffer to the longest lane's (4 x the 547k lane's keys "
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
        "indexer runs ONE ring call a layer: ring_indexer_score_dsa takes per-device query-row ranges (row range, key "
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
    "PACKED_HIST_OWNED": Setting(
        "on",
        ("on", "off"),
        "PB.HG (OWNER 2026-11-21), read per chunk (CALL-TIME, listed in bringup/hooks.py batch_call_settings and "
        "refreshed in batch_call_apply). A chip-aligned packed chunk (PACKED_CHIPS=on) with its gathers hidden "
        "(PACKED_GATHER_HIDE=on): on = each segment's compressed history (every KV source's prefetch, pieces and tail) "
        "goes ONLY to the chips that segment owns (an idle chip: segment 0's, as the sdpa's lane map reads), every chip "
        "receiving exactly one history into ONE buffer a source (the source's own; no lane buffers): every source chip "
        "sends its records of every segment to that segment's chips in ONE program a source (tt/owned_gather.py: "
        "fabric unicasts routed by the fabric's tables, the destination chips, row ranges and record buffers runtime "
        "values from the chunk header; no program a layout); the tail lands in place (no tail buffer, no slice_write). "
        "off = PB.9G / PB.MB4: every segment's history all-gathered to all chips into its lane's buffer. The same "
        "bytes at the same rows of every chip's table (data moves)",
    ),
    "PACKED_KEYS_OWNED": Setting(
        "on",
        ("on", "off"),
        "PB.KR (OWNER 2026-11-21, option 1), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings and refreshed in batch_call_apply). A chip-aligned packed chunk (PACKED_CHIPS=on, "
        "PACKED_GLUED_DYNAMIC=on) whose histories go to their own chips (PACKED_HIST_OWNED=on): on = each segment's "
        "decoded index keys go ONLY to the chips that segment owns (tt/owned_keys.py through tt/owned_gather.py, one "
        "program a source: the history [0, c wr) as pieces beside the attention phases between the decodes' region "
        "and the source's indexer (hidden like the history prefetch), the chunk's own rows [c wr, hi) at the indexer) "
        "into ONE gathered key buffer a source, then each chip scores its rows on its own keys "
        "(ttnn.bringup.ring_indexer_score_dsa keys_gathered: no ring all-gather, every grid column computes); the "
        "same top-k. off = PB.7C: the one-call ring moves every segment's keys around the SP ring to every chip. "
        "Single-request chunks are unchanged either way",
    ),
    "PACKED_CWRITE_FAST": Setting(
        "on",
        ("on", "off"),
        "PB.GAP (OWNER 2026-11-22: the largest item of a chip-aligned 4 x 2k chunk over one single 8192 chunk at "
        "139264 was its compressor section: +15 ms of launch host, +1.9 ms device), read per call (CALL-TIME, listed in "
        "bringup/hooks.py batch_call_settings and refreshed in batch_call_apply). on = (1) the glued chunk's "
        "compressed-row keep mask (tt/glued_derive.py ckeep, once a chunk) zeroes its L1 batch once and writes 8 tiles "
        "behind one barrier (was 2 KB zeroed and a barrier a tile: 1.13 ms on one core for 4096 rows); (2) the packed "
        "served writes (tt/compressor.TtServedRows.write_lanes, every segment's KV and index-key rows of a layer) read "
        "each segment's rows through update_padded_kv_cache's input row window (a runtime value) instead of a ttnn.slice "
        "copy a segment and cache kind (~0.4 ms of host a slice). The same bytes either way. off = PB.KR's code. "
        "Single-request chunks are unchanged",
    ),
    "HIST_OWNED_LINKS": Setting(
        "2",
        ("2", "1"),
        "PB.HG (PACKED_HIST_OWNED=on, tt/owned_gather.py): fabric links (port cores) a direction of the owned history "
        "send (1 + 4 x links cores in the gather column; 2: 9 of the Galaxy's 10). Load-time (the sender's programs)",
    ),
    "PACKED_CHIPS": Setting(
        "on",
        ("on", "off"),
        "PB.9G (OWNER 2026-11-21: chip-aligned lanes), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). With PACKED=on and PACKED_GLUED=on every packed chunk (a tt/packed.GluedChunk, or a "
        "fixed-lane header as the glued chunk of its live segments) runs the one-call glued path (tt/packed_glued.py, "
        "per-chunk tables derived on the device from the chunk header). on = chip-aligned lanes: rows of two requests "
        "never share a chip; each segment owns a contiguous run of whole chips (starts and lengths multiples of the rows "
        "a chip, chunk / (SP TP) = 256 on the 8x4; its last chip padded; splits on chip boundaries; tt/packed.GluedChunk "
        "align); engine rows = model rows. off = PB.9X's back-to-back glued layout (rows of two segments may share a "
        "chip), the A/B's previous side. Replay (encoder) segments run in the one call either way; the fixed 2048-row "
        "lanes and path (b) (per-segment moves) are removed: a chunk the one call cannot run raises. Default on",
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
        "and sizing before PK8.1 (the bring-up forks chunk_program_ttnn / layer_send_ttnn then run their option-off "
        "programs, the same programs as the original ttnn.chunk_program / ttnn.layer_send)",
    ),
    "COMMON_VALUE_SLOTS": Setting(
        "on",
        ("on", "off"),
        "PB.9X, read per call (CALL-TIME, listed in bringup/hooks.py batch_call_settings). With POS_DYNAMIC=on: on = two "
        "whole-grid prepared programs take their per-run values as COMMON runtime args (prepare_program's common value "
        "slots: one patch a program instead of one a core a chip): ttnn.bringup.unpack_fp8_rows (fork option "
        "common_values: the index-key decodes, ~0.33 -> ~0.06 ms of host a call on the 8x4, 24 calls a packed chunk) "
        "and the glued RoPE rows' program (tt/lane_rows.GluedRows: the pieces, ~0.39 ms of host a call before). "
        "The same bytes. off = per-core value slots (MB.2's). (The history pack, PB.MB4: ttnn.bringup.ckv_bfp4_rows, "
        "always common value slots, either side)",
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
    "PACKED_LONG_HIDE": Setting(
        "off",
        ("off", "on"),
        "PB.6L (OWNER 2026-11-19 20:55, overseer 2026-11-20 08:25), read per chunk (CALL-TIME, listed in bringup/hooks.py "
        "batch_call_settings). With PACKED_GATHER_HIDE=on: the per-segment history gathers hidden at ~1M histories too. "
        "on = (a) a lane's index-key history decodes on the whole compute grid when it is long (>= "
        "index_keys.DECODE_WIDE_ROWS rows a chip; shorter ones stay on PB.3K's 4 x 2 rectangle: their host cost); (b) "
        "every history item gathered in pieces of <= gather_hide.PIECE_ROWS rows an owner (ttnn.bringup."
        "high_bw_all_gather gathered_dim_start: an owner's row range into its fixed slot), each item packed into a "
        "record buffer of its own for the chunk; (c) the pieces planned over every cover region before their source's "
        "reader by estimated ms (attention phases, the decodes one step a segment, and the index top-k of the "
        "source layers, a region too), earliest source first; off = PB.3H's plan (whole items, the most urgent source's "
        "items over the attention phases before its reader). The same bytes at the same rows (data moves, row-local "
        "decodes, the top-k on its own 110 cores). Default off (the task's: on = the change; the gate sets it)",
    ),
    "GATHER_PLAN": Setting(
        "on",
        ("on", "off", "a", "b", "c", "ab", "ac", "bc", "abc"),
        "GH.1 (OWNER 2026-12-01), read per packed chunk (tt/gather_hide.Hide; a held model takes another value through "
        "packed_common.switch / the settings snapshot). With PACKED_GATHER_HIDE=on (a packed chunk whose history gathers "
        "are hidden): which fixes of the gather plan are on (letters; on = gather_hide.GATHER_PLAN_ON, the measured "
        "choice; off = the plan before GH.1). b = the index-key send pieces (PB.KR, PACKED_KEYS_OWNED) planned in the "
        "SAME per-region budget as the history pieces (one earliest-deadline plan, tt/gather_hide.Hide._long_plan; at "
        "short histories each source's key piece on the least loaded attention phase before its reader) instead of "
        "on top of regions the history plan already filled; c = what no region's cover takes is sent serially at its "
        "reader (history at the table, keys at the indexer) instead of overrunning its last region; a = the regions "
        "beside the DRAM-bound decodes / top-k planned at the measured beside-DRAM rate (gather_hide.DEC_COVER_A, "
        "TOPK_COVER_A). The same bytes at the same rows either way (data moves; only when and beside what)",
    ),
    "PACKED_GATHER_ENGINE": Setting(
        "on",
        ("on", "off"),
        "GE.1 (OWNER 2026-12-01), read per packed chunk (tt/gather_hide.Hide; a held model takes another value through "
        "packed_common.switch / the settings snapshot). With PACKED_GATHER_HIDE=on and PACKED_HIST_OWNED=on (a "
        "chip-aligned packed chunk): on = the device-side gather engine (tt/gather_engine.py, ttnn.bringup.gather_engine: "
        "ONE launch a gather-hide region walks a static, deadline-sorted piece table built on the host at the chunk's "
        "start, paced by a control word the compute side writes; what is left at a deadline is drained there); off = "
        "GH.1's host-planned, host-launched pieces (GATHER_PLAN). Single requests: SINGLE_GATHER_ENGINE (GS.1). The "
        "same bytes at the same rows either way (data moves; only when and beside what)",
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
    "GATHER_ENGINE_PLACE": Setting(
        "col11",
        ("col11", "row0"),
        "GE.1: the gather engine's cores. col11 = the grid's last column (tt/gather_hide.Split's gather sub-device: the "
        "only placement the model's regions can use, their ops' grids start at (0, 0)); row0 = the first row under the "
        "Ethernet row (op-level bench only: tests/perf/test_gather_engine_ab.py::test_gather_engine_place)",
    ),
    "GATHER_ENGINE_QUANTUM_US": Setting(
        60.0,
        None,
        "GE.1: the gather engine's quantum (the work between two reads of its control word: the most a region's "
        "compute end can be overrun by) in estimated us of a chip's sends (tt/gather_engine.SEND_BYTES_US)",
    ),
    "GATHER_ENGINE_BACKOFF": Setting(
        "none",
        ("none", "dec", "topk", "dec+topk"),
        "GE.1: the region types where the gather engine starts no quantum (a back-off region: the engine is launched "
        "and waits, a started quantum completes). dec = the index-key decodes (DRAM-bound), topk = the index top-k. "
        "none = every region open (measured: results/GE.1_report.md)",
    ),
    "GATHER_ENGINE_MIN_HIST": Setting(
        393216,
        None,
        "GE.1 (overseer 2026-12-01: no rung may get worse), read per packed chunk from runtime data: with "
        "PACKED_GATHER_ENGINE=on the engine runs a chunk only when its longest segment history (the largest segment "
        "start, tokens; the chunk header's) is at least this; shorter chunks keep GH.1's plan (GATHER_PLAN). Both "
        "paths are warmed at startup (runners/adapter.compile: the far glued kinds again with the engine forced off), "
        "so the choice builds no program. 0 = the engine at every history. Measured (4x2k, engine at every history vs "
        "off, wall gain): 131k -1.49, 262k -0.83, 524k +0.30 (noise), 786k +0.86, 1M +1.61 ms: 655360 (640k) kept "
        "GH.1's plan up to 524k (results/GE.1_report.md). GZ.1 (with GATHER_ENGINE_ORDER / LOOKAHEAD / SCORE / "
        "KEYS_EARLY on; engine vs GH.1's plan, wall gain, exposure gain): 262k -0.29 / -0.38 ms walls (4x2k / "
        "4x1792s), 393k +0.45 / +1.61, 524k +0.22..+1.14 / +0.74..+1.80 (walls) / +0.8..+1.6 (exposure), host flat: "
        "393216 (384k) (results/GZ.1_report.md)",
    ),
    "GATHER_ENGINE_STALL": Setting(
        "compute",
        ("compute", "all"),
        "GE.1: the sub-devices a host write / read / event waits for inside a gather-engine region (the mesh's stall "
        "group, set after the region's sub-device load; the next load resets it). compute = the compute sub-device only "
        "(the engram worker's uploads of a later layer's rows, ENGRAM_ASYNC=on, no longer wait for the engine's walk: "
        "DS41-440); all = TT-Metal's default (every sub-device: the queue waits until the engine runs out of ready work)",
    ),
    "GATHER_ENGINE_SKIP": Setting(
        "est",
        ("est", "off"),
        "GE.1: est = a gather-hide region launches the gather engine only while the host's estimate of the walk "
        "(its pieces at the engine's rate) is not used up by the estimated covers of the regions launched so far "
        "(tt/gather_hide.ENGINE_*; a tails region with its tails always); what the estimate misses is sent by the "
        "deadline's drain (the same bytes). off = every region launches it until the last deadline is drained",
    ),
    "GATHER_ENGINE_ORDER": Setting(
        "consumer",
        ("consumer", "source"),
        "GZ.1 (OWNER 2026-12-01), read per packed chunk the engine takes: the table's deadlines. consumer = each source "
        "s has three deadline slots in its readers' order: K(s) the decoded index keys (drained before s's indexer "
        "score), H(s) the compressed history and T(s) its tails (drained before s's sparse_sdpa, after the score and "
        "the top-k); the table K(s), H(s), T(s) a source. source = GE.1's table H(s), K(s), T(s) with H and K in one "
        "slot, drained together before the score. Data movement only: the same bytes at the same rows either way",
    ),
    "GATHER_ENGINE_LOOKAHEAD": Setting(
        "on",
        ("on", "off"),
        "GZ.1 (OV-108, OWNER 2026-12-01): on = a region's walk passes over a piece whose ready bit is not set (its pack "
        "or the key decodes have not run) and sends the next ready one in table order (each core's progress a piece "
        "kept in the table's progress pages; table order stays the priority, a started quantum completes); off = the "
        "walk stops at the first piece not ready (GE.1's strict order)",
    ),
    "GATHER_ENGINE_SCORE": Setting(
        "on",
        ("on", "off"),
        "GZ.1 (OWNER 2026-12-01): on = the packed indexer score of a KV-source layer (the ring scorer on keys already "
        "gathered, 11 x 10, no fabric) is a gather-hide region of the engine (after the keys' drain: the history and "
        "the later sources' pieces walk beside it); off = the score runs with the engine stopped (GE.1)",
    ),
    "GATHER_ENGINE_KEYS_EARLY": Setting(
        "on",
        ("on", "off"),
        "GZ.1 (OWNER 2026-12-01): on = the packed chunk's index-key decodes (the first engram wait's region) run source "
        "by source (every segment's keys of the first index source first), and each source's key piece is ready for "
        "the gather engine as soon as its decodes are enqueued (a device ready word written in queue order inside the "
        "region; the walk takes it from there) instead of after the whole region; off = segment by segment, every key "
        "piece ready from the next region (GE.1). The same decodes into the same buffers either way",
    ),
    "SINGLE_GATHER_ENGINE": Setting(
        "on",
        ("on", "off"),
        "GS.1 (OWNER 2026-12-01), read per single chunk (tt/single_gather.py; a held model takes another value through "
        "packed_common.switch / the settings snapshot). With HISTORY_GATHER_HIDE=on and HISTORY_FORMAT=bfp4 on a mesh "
        "with a free gather column (the Galaxy): on = a single request's KV-source history sends on GE.1's gather engine "
        "(ttnn.bringup.gather_engine: one table a chunk, one piece a source; the engine walks it beside every executed "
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
    "SINGLE_GATHER_AT": Setting(
        "engram",
        ("layer0", "engram"),
        "GS.1, read per single chunk: where the engine's table is written and its walk begins. layer0 = before the "
        "chunk's first executed layer (its attention phase the first region); engram = at the first engram layer's "
        "wait for its host rows (the host builds the table while the engram worker runs; the first region is the wait). "
        "Measured (8192, 1M, one load, 8 walls a side): layer0 -3.15 ms wall (its table and pack on the host before "
        "layer 0, the device idle), engram +0.95 ms",
    ),
    "SINGLE_GATHER_IDLE": Setting(
        "on",
        ("on", "off"),
        "GS.1, read per single chunk: on = the first engram layer's wait for its host rows is a gather-engine region "
        "too (the pending packs, then the host's wait while the engine walks: the device idles there, P.73); off = the "
        "wait as it is",
    ),
    "SINGLE_GATHER_COVER_MS": Setting(
        1.0,
        None,
        "GS.1: the planning estimate of the history sends an attention phase hides at an 8192 chunk (ms at the "
        "engine's rate; scaled by chunk / 8192): with GATHER_ENGINE_SKIP=est a phase launches the engine only while "
        "the estimated walk is not used up by the phases launched before it (fewer regions: less host time). Measured "
        "(8192, 1M): 1.0 +0.95 ms wall (7 regions), 1.6 -0.36 ms (5 regions: source 14 drained 0.55 ms at L14)",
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
        "917504 (896k, between the 786k and 1M rungs) keeps the serial path up to 786k",
    ),
    "PREFILL_END": Setting(
        "cap",
        ("cap", "end"),
        "P.49 (OWNER 2026-11-12, contract change authorized from decode's review: Brian Liu 2026-11-06, Kartik "
        "2026-11-11). Where the serving runtime (tt/runners/adapter.py prefill_chunk) stops computing a chunk. cap (the "
        "default) = at decode's cap of the chunk's actual_end (snapshot_cap: actual_end // KV_BLOCK_SIZE x "
        "KV_BLOCK_SIZE): positions >= cap are pad (masked, not attended, never written: not the window ring, the "
        "snapshot, the compressed KV, the index keys or the engram id history); the chunk still runs at its fixed "
        "padded size and acks every layer with the engine's (actual_start, actual_end). A chunk whose cap is at or "
        "below its start computes nothing and only rewrites each layer's snapshot at cap before its ack. A non-last "
        "chunk ends on a kv block (starts are block-aligned and the chunk size a multiple of the block), so only the "
        "request's last chunk is shortened; decode replays [cap, prompt_len) itself. end = P.42's path: compute and "
        "write every position up to actual_end (only what is served is clamped at cap). Only the serving runtime reads "
        "it; the model's own layer calls take the end they are given",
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
    "NORM_INTO_MOE": Setting(
        "on",
        ("on", "off"),
        "P.21 (owner pick 2026-10-31, opportunity #7; MOE_IMPL=block with MOE_HEAD=fused): on = ffn_norm writes the "
        "MoE block's own x buffer (MoEBlock.input_buffer(), read in place: no bf16 -> bf16 copy) and, through the "
        "rms_norm fork's bfp8_twin option, the fused head's bfloat8_b x (xq) in the same program (y rounded to bf16 "
        "as the bf16 output, then packed to bfp8 in one rounding = the typecast it replaces, bit for bit; the head "
        "skips its typecast). Same bytes. off = ffn_norm writes its own buffer, the head copies it and typecasts xq "
        "(the path before P.21)",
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
    "TINY_KERNELS": Setting(
        "on",
        ("on", "off"),
        "P.24 (galaxy 8x4, owner pick 2026-10-31, opportunity #10): on = two tiny op chains as one fork program each: "
        "the compressor's ratio-2 pair pooling (reshape, 4 slices, maximum, 2 subtract, 2 exp, add, 2 divide, "
        "2 multiply, add on [S/SP, 2 x 512] fp32 a layer) is ttnn.bringup.pair_pool (new fork pair_pool_ttnn, prepared, "
        "load-time output); the engram gates (3 slices, 2 x (multiply, add, rsqrt), 3 multiply, abs, maximum, sqrt, "
        "neg, ltz, where, sigmoid on [rows, 4]) are an epilogue of the engram pass (mhc_pre_xing_pack option "
        "engram_gate_eps: the gates in columns 12..15 of its row, read by mhc_post through post_col; OWN_ROWS=on, where "
        "the row's sums are whole). The same fp32 steps with the stock ops' SFPU bodies, each step one fp32 rounding. "
        "off = the op chains (the path before P.24)",
    ),
    "MAX_WORKER_CORES": Setting(
        110,
        None,
        "Agent rule 18 (OWNER 2026-12-01, replaces every earlier wording; FIX.15, P1.4, P1.6d): on a Galaxy (cluster "
        "type GALAXY / TG / BLACKHOLE_GALAXY) AT MOST this many Tensix cores of a chip run MATMUL at the same time "
        "(the chassis' supply trips on a matmul's current step, di/dt); nothing else is capped. tt/cores.py: matmul "
        "programs (the program configs: worker_grid, 11 x 10 = 110 of the Galaxy's 12 x 10; grouped_matmul) and the "
        "cores of a fused op that run matmul compute (max_grid / mm_cores: sparse_sdpa, rms_norm, mhc_pre, "
        "mhc_post with stats, the RoPE fork, ring_indexer_score_dsa's score cores) stay within it (11 x 10); a fused "
        "op's non-matmul roles may use the whole 12 x 10 grid: the ring score's all-gather workers (CORE_CAPS), and "
        "the MoE block (P1.7: no cap of its own - main's plans hold its matmul cores, the routed gate/up + down "
        "48 + 32 and the head's shared-expert engines <= 11 x 10, while its ports, relays, injectors, movers and "
        "accumulators take the whole grid; tests/test_p17_moe_plan.py checks the count), and every non-matmul op "
        "(NONMM_MAX_CORES, DM_GRID, CORE_CAPS) take the whole grid; inside a gather-hide region every op stays on its "
        "compute sub-device (the matmul grid). Results/P1.6d_report.md: the program-by-program map. Other boxes keep "
        "the full grid. 0 = no cap anywhere (the path before FIX.15, for comparison only; never on a Galaxy in service)",
    ),
    "NONMM_MAX_CORES": Setting(
        0,
        None,
        "owner 2026-11-18 / 2026-12-01 (rule 18: only the cores running matmul compute stay within MAX_WORKER_CORES "
        "= 11 x 10; non-matmul work, and a fused op's non-matmul roles, may use the full 12 x 10 grid): the core count "
        "of the stock NON-matmul ops (tt/cores.py sub_cores and its helpers: to_rm, to_tile, maximum, typecast) where "
        "MAX_WORKER_CORES applies. 0 = the full grid (120 on the Galaxy; the rule). 110 = the behaviour before "
        "2026-11-18, for comparison only",
    ),
    "CORE_CAPS": Setting(
        "matmul",
        ("matmul", "op"),
        "P1.6d (OWNER 2026-12-01, agent rule 18: AT MOST 110 cores of a chip run MATMUL at the same time; nothing "
        "else is capped; a fused op caps only the cores of its matmul phases). matmul = the cap follows the matmul "
        "kernels (tt/cores.py nonmm_grid / rope_grid, indexer.score_config): the mHC forks without a matmul phase "
        "(mhc_pre_xing incl. its collapse and pack-stats modes, plain mhc_post) on dm_grid (the whole grid; a "
        "gather-hide region's compute sub-device inside one); the RoPE fork (llama's compute: x @ trans_mat, "
        "matmul_tiles on every core) on max_grid; the fused ring indexer score's all-gather worker column past "
        "max_grid (fork option ccl_beyond_grid: the score's matmul cores keep the whole 11 x 10, the workers the 12th "
        "column; outside gather-hide regions); the stock fp8 row cast's core limit (compressor.cast_core_limit) the whole "
        "grid. The index top-k (no matmul) stays on mm_cores either way (DS41-427). op = the grids before P1.6d "
        "(those mHC forks on max_grid, the RoPE fork on dm_grid, the ring score's workers inside max_grid, the cast "
        "limit MAX_WORKER_CORES). Data placement only: the same bytes either way",
    ),
    "DM_GRID": Setting(
        "full",
        ("full", "capped"),
        "P1.4 (OWNER 2026-11-30 Phase 1 step 4, main's convention: matmuls only stay within MAX_WORKER_CORES): the "
        "max_grid of the data-movement forks and of the model's own data-movement ops where MAX_WORKER_CORES applies "
        "(tt/cores.dm_grid): embedding, update_padded_kv_cache, rotary_embedding_indexed (incl. chain mode), ckv_bfp4 / "
        "ckv_bfp4_rows, bfp_round, pack_fp8_rows / unpack_fp8_rows, pair_pool, block_max_bf16 / block_gather / "
        "block_keys, the load-time zero fill. full = None (the op's whole grid, 120 cores on the Galaxy; inside a "
        "gather-hide region its compute sub-device, 11 x 10). capped = max_grid (11 x 10) everywhere: the grids before "
        "P1.4. Data movement: the same bytes either way. The three cap-only forks (nlp_concat_heads, slice_write, "
        "nlp_create_q_heads_split) are retired for the stock ops (whole grid) under either value, and the wo_a "
        "grouped_matmul writes its output concatenated (concat_out) under either value",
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
    "NATIVE_FUSIONS": Setting(
        "on",
        ("on", "off"),
        "NC.9 (OWNER 2026-11-28, the remaining tiny-op fusions), read per call (a call-time switch). on = the engine's "
        "ids put into natural order by the embedding's own reader (ttnn.bringup.embedding server_start / server_valid "
        "/ clamp_max: no IdsReorder kernel, no ids tensor), and the page copies into one destination done in one "
        "ttnn.chunk_program (tt/page_copy.page_copy_many: the replay rotation's two, the window carry's zeros + rows). "
        "Bit-identical to off. off = NC.7's sequence (IdsReorder then the embedding; one page copy a piece)",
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
