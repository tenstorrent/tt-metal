# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The switches that change what Flash-Next runs, read in one place, and the active-configuration line.

Every entry point (vLLM wrapper, generator, demo, bench, tests) builds the model through Qwen38FlashNextModelArgs, which
takes a RunConfig (RunConfig.from_env() unless one is given), so they all apply the same values the same way. This
module is the only Flash-Next code that reads these environment variables (tests/test_run_config.py checks it).

| Variable                      | Switch                                     | Default |
|-------------------------------|--------------------------------------------|---------|
| QWEN38_GDN_DECODE_FUSED       | fused gdn_decode kernel for the GDN decode | 1       |
| QWEN38_GDN_CONV_FUSED         | fused GDN decode conv (needs DECODE_FUSED) | 1       |
| QWEN38_GDN_NORM_FUSED         | GDN output norm op (needs CONV_FUSED)      | 1       |
| QWEN38_GDN_DRAM_READERS       | DRAM-sharded GDN in-proj, readers per bank | -       |
| QWEN38_SPARSE_PREFILL         | sparse MoE experts in prefill              | 1       |
| QWEN38_SPARSE_MIN_TOKENS      | fewest tokens per row of a sparse MoE pass | 1024    |
| QWEN38_BATCH_POST_COMBINE     | batched sparse MoE post-combine reads      | 0       |
| QWEN38_MULTICORE_ROUTER       | multicore TopK MoE router                  | 1       |
| QWEN38_FUSED_SHARED_EXPERT    | shared expert gate/up/scale as one linear  | 1       |
| QWEN38_FUSED_HC               | fused hyper-connection programs in decode  | 1       |
| QWEN38_FUSED_HC_PREFILL       | fused hyper-connection programs in prefill | 1       |
| QWEN38_HC_READ_V2             | fused read as one program (needs FUSED_HC) | 1       |
| QWEN38_MOE_DECODE_L1          | decode MoE routed-path intermediates in L1 | 1       |
| QWEN38_MOE_DECODE_GLUE        | decode MoE: split view, k-sum as a matmul  | 1       |
| QWEN38_FUSED_ROUTER_TAIL      | decode MoE router tail as one program      | 1       |
| QWEN38_MOE_EXPERT_WEIGHTS     | routed experts: bf8 / bfp4 / bfp4-gate-up  | bfp4    |
| QWEN38_MOE_FUSED_KSUM         | decode MoE k-sum as one program            | 1       |
| QWEN38_MOE_ACTIVE_EXPERTS     | MoE: read only the selected experts        | 1       |
| QWEN38_MOE_KSUM_RM_WEIGHTS    | fused k-sum reads ROW_MAJOR router weights | 1       |
| QWEN38_FUSED_PROJ             | fused attention / GDN input projections    | 1       |
| QWEN38_NGRAM_PRELOAD          | n-gram table into the page cache at start  | 1       |
| QWEN38_NGRAM_PRELOAD_WAIT_S   | most seconds startup waits for the preload | 300     |
| QWEN38_NGRAM_LOOKUP_AHEAD     | prefill n-gram lookups one pass ahead      | 0       |
| QWEN38_FUSED_BOUNDARY         | decode block boundaries (needs FUSED_HC)   | 0       |
| QWEN38_ASYNC_TP_REDUCE        | async TP all-reduce in decode (row layout) | 0       |
| QWEN38_ROW_SPLIT              | row-split prefill at concurrency 1 (vLLM)  | 1       |
| QWEN38_SLOT_PREFILL_CACHE     | persistent slot prefill traces            | 0       |
| QWEN38_PREFILL_CACHE_C32      | full-mesh cached prefill                  | 0       |
| QWEN38_PREFILL_CACHE_C32_LENGTHS | full-mesh trace lengths                | all six |
| QWEN38_SPLIT_MIN_TOKENS       | shortest prompt that takes the row split   | 2048    |
| QWEN38_SPLIT_KEEP_SNAPSHOTS_S | other chips' snapshots a hit doesn't split | 60      |
| QWEN38_SPLIT_KEEP_MAX_EXTRA_S | most seconds a keep may add to a request   | 10      |
| QWEN38_SPLIT_KEEP_REUSE       | expected reuses of a fresh kept snapshot   | 1.0     |
| QWEN38_SERVING_DRAM_HEADROOM_MB | DRAM per chip split capture leaves free | 4096    |
| QWEN38_DRAM_CENSUS            | log what each served prefill leaves in DRAM | 0       |
| QWEN38_SPARSE_FABRIC2D        | fabric-2D dispatch / combine (sparse MoE)  | 1       |
| QWEN38_FABRIC_PAYLOAD_BYTES   | fabric packet payload (bytes, experiments) | -       |
| QWEN38_DECODE_MATMUL_CONFIGS  | tuned decode matmul configs (slot layout)  | 1       |
| QWEN38_FUSED_CANDIDATES       | sampling candidates from one program pair  | 1       |
| QWEN38_TRACE_REGION_SIZE      | trace region the traced decode needs       | 700 MB  |
| QWEN38_DEVICE_TOKEN_FEEDBACK  | greedy ids merged and fed back on device   | 1       |
| QWEN38_DEVICE_SAMPLING        | sampled tokens drawn on device (vLLM)      | 0       |
| QWEN38_HF_OVERRIDES           | RoPE without vLLM (none: config.json's)    | YaRN    |
| QWEN38_MROPE_POSITIONS_FACTOR | YaRN range from N x original positions     | 4       |
| QWEN38_PREFIX_CACHE           | prefix caching on the vLLM server          | 0       |
| QWEN38_PREFIX_CACHE_SNAPSHOTS | GDN / PLE state snapshots per user (cache) | 4       |
| QWEN38_SPEC_GDN_SCAN          | verify rows: GDN scan, PLE, attn proj      | 1       |
| QWEN38_SPEC_POLICY            | served spec decode step width (vLLM)       | -       |
| QWEN38_SPEC_GUMBEL            | sampled spec steps: Gumbel-coupled greedy  | 1       |
| QWEN38_KV_WRITE_TRANSPOSED    | attention KV write: heads on dim 1         | 1       |
| QWEN38_MTP_FUSE_HIFI4         | MTP fuse norms / projections HiFi4 + fp32  | 1       |
| QWEN38_SPEC_READ_CQ           | spec step reads on a 2nd command queue     | 1       |
| QWEN38_VERIFY_NGRAM_BF16      | verify n-gram embeddings in a bf16 row     | 1       |
| QWEN38_VERIFY_CHIP_ROWS       | verify inputs: one per-chip row, one write | 1       |
| QWEN38_VERIFY_GDN_CAST_ONCE   | verify GDN inputs: one fp32 cast per layer | 1       |
| QWEN38_VERIFY_GDN_ROWS_SCAN   | verify GDN body as one program (rows scan) | 1       |
| QWEN38_PLE_TAP_CHAIN          | PLE decode / verify conv as a tap chain    | 0       |
| QWEN38_QSA_FAST_SCORES        | QSA decode / verify block scores, 2 mms    | 1       |
| QWEN35_GDN_STATE_BF16         | bf16 GDN recurrent state (not supported)   | 0       |
| QWEN35_GDN_DECODE_BF16        | bf16 unfused GDN decode (not supported)    | 0       |

The two QWEN35_* variables are also read by the qwen36 GDN this model inherits, so they cannot be set per model; they
are reported, and must stay unset (bf16 state disables the fused GDN decode and the row-split prefill).

Without QWEN38_HF_OVERRIDES the bench, demo and tests run the model card's YaRN (DEFAULT_HF_OVERRIDES), as the serving
spec's --hf-overrides does; QWEN38_HF_OVERRIDES=none runs config.json's plain RoPE. vLLM passes its own hf_config, which
the model takes as it is (the default is not compared with it).

The YaRN correction range is not part of those parameters: it is computed from QWEN38_MROPE_POSITIONS_FACTOR x
original_max_position_embeddings in every entry point, the vLLM server included. 4 is what vLLM 0.30, the server of the
GPU references, computes (dims 16-24); 1 is HF Transformers' own range (dims 14-22).

The defaults are what serving runs, so the serving spec sets none of these and the bench, demo and server agree without
any variable; a variable is for an experiment against that default.

At start-up every entry point logs one line (log_active_config) with what is actually active, read from the built
model rather than from the switches, plus the tt-metal commit; the bench also stores it with each result.
"""

import functools
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger

GDN_DECODE_FUSED_ENV = "QWEN38_GDN_DECODE_FUSED"
# With the fused GDN decode: the conv (window shift, conv, SiLU) as gdn_conv_decode and q / k / v read by
# gdn_decode_qkv straight from its output (TEN-106); off: the ttnn conv chain and slices before gdn_decode.
GDN_CONV_FUSED_ENV = "QWEN38_GDN_CONV_FUSED"
# With GDN_CONV_FUSED_ENV: the output norm and gate as one op, gdn_rms_norm_gated (TEN-106); off: the ttnn norm and
# gate (reshape, rms_norm, reshape, sigmoid, multiply).
GDN_NORM_FUSED_ENV = "QWEN38_GDN_NORM_FUSED"
# The GDN input projection as a DRAM-sharded decode matmul with this many readers per DRAM bank (1-3, Task 65.4);
# unset: the interleaved linear.
GDN_DRAM_READERS_ENV = "QWEN38_GDN_DRAM_READERS"
SPARSE_PREFILL_ENV = "QWEN38_SPARSE_PREFILL"
# The fewest tokens per mesh row of a prefill pass that takes the sparse experts (MoEConfig.sparse_min_tokens): a
# multiple of sparse_moe.SPARSE_TOKEN_MULTIPLE, for tuning the threshold against the dense path.
SPARSE_MIN_TOKENS_ENV = "QWEN38_SPARSE_MIN_TOKENS"
SPARSE_TOKEN_MULTIPLE = 64  # sparse_moe.SPARSE_TOKEN_MULTIPLE (this module does not import ttnn)
BATCH_POST_COMBINE_ENV = "QWEN38_BATCH_POST_COMBINE"
MULTICORE_ROUTER_ENV = "QWEN38_MULTICORE_ROUTER"
FUSED_SHARED_EXPERT_ENV = "QWEN38_FUSED_SHARED_EXPERT"
# The hyper-connections' fused decode programs (tt/fused/), HyperConnection(fused=...).
FUSED_HC_ENV = "QWEN38_FUSED_HC"
# The hyper-connections' fused prefill programs, HyperConnection(fused_prefill=...): the write (tt/fused/hc_write.py,
# bitwise the chain) and the read's stream norms, activations and stream sum (hc_stream_norm.py, hc_act.py,
# hc_stream_sum.py; the chain's rounding points, not its summation order). TEN-120, 2026-11-26 at 1024 x 32 users: TTFT
# 2533 -> 2338 ms (prefill is host-bound: 59 -> 13 ops per layer), real-weights accuracy (test_galaxy_model) unchanged.
FUSED_HC_PREFILL_ENV = "QWEN38_FUSED_HC_PREFILL"
# The fused hyper-connection read as one program instead of two (tt/fused/hc_read.py hc_read_v2, Task 137),
# HyperConnection(read_v2=...). It acts only where QWEN38_FUSED_HC=1 runs the fused programs and hc_read_v2 takes the
# operands; elsewhere the two programs (fused) or the chain (not fused) run.
HC_READ_V2_ENV = "QWEN38_HC_READ_V2"
# Decode MoE (MoEConfig.decode_l1 / decode_glue): the routed path's intermediates in L1, and fewer ops between its big
# ops (the expert split of the activations as a view, the routing-weighted sum over k as one matmul).
MOE_DECODE_L1_ENV = "QWEN38_MOE_DECODE_L1"
MOE_DECODE_GLUE_ENV = "QWEN38_MOE_DECODE_GLUE"
# Decode MoE router tail as one program (tt/fused/router_tail.py): softmax, top-k, renormalization and the casts /
# layouts after the router matmul, instead of ~10 programs with a single-core gather. On by default: replay matches
# eager, the traced slot decode matches HF, serving compiles nothing after start-up, and decode at ISL 8192 / batch 32
# takes 76.0 ms per step against 78.0 ms with the multicore router (same code, 2026-11-26).
FUSED_ROUTER_TAIL_ENV = "QWEN38_FUSED_ROUTER_TAIL"
# The routed experts' weight format (tt/moe.py EXPERT_WEIGHTS): bf8 (gate / up / down bf8_b), bfp4 (all
# bfp4_b) or bfp4-gate-up (gate / up bfp4_b, down bf8_b). Decode and the sparse prefill read the same weights, so one
# format serves both and no second copy is kept. bfp4 by default: mmlu_pro shows no accuracy loss against bf8.
MOE_EXPERT_WEIGHTS_ENV = "QWEN38_MOE_EXPERT_WEIGHTS"
EXPERT_WEIGHT_FORMATS = ("bf8", "bfp4", "bfp4-gate-up")
# Decode MoE (MoEConfig.fused_ksum, with decode_glue): the weighted sum over k after the combine as one program
# (tt/fused/moe_ksum.py), the tilize of the combine output included. On by default: bit-identical to the four programs
# it replaces, replay matches eager, the traced slot decode matches HF and serving compiles nothing after start-up.
MOE_FUSED_KSUM_ENV = "QWEN38_MOE_FUSED_KSUM"
# MoE at decode and speculative verify steps (MoEConfig.active_experts): the routed expert matmuls read only the
# weights of the experts some dispatched token selected (ttnn.matmul_active_groups on the mask of
# tt/fused/expert_mask.py). On by default.
MOE_ACTIVE_EXPERTS_ENV = "QWEN38_MOE_ACTIVE_EXPERTS"
# Decode MoE (MoEConfig.ksum_rm_weights, with fused_router_tail + fused_ksum + decode_glue): the fused k-sum reads the
# router tail's ROW_MAJOR weights [1, 1, N, k] as they are, so the tilize of the weights between the two programs (one
# program + its gap per MoE layer) does not run. The reader copies the same bf16 values either way, so the sum is
# bitwise the same (host emulation in tests/test_moe_ksum.py); the k-sums that need TILE weights tilize them themselves.
MOE_KSUM_RM_WEIGHTS_ENV = "QWEN38_MOE_KSUM_RM_WEIGHTS"
# One input-projection matmul per layer: the GDN's [qkv | z | a | b] and the one-user-per-chip attention's
# [q | k | v | gate] weights, interleaved in DRAM (Galaxy sets no DRAM-sharded weights, which used to turn both off).
FUSED_PROJ_ENV = "QWEN38_FUSED_PROJ"
# Read the PLE n-gram table (~95 GiB, memory-mapped) into the page cache in the background at startup: a decode step
# looks up ~500 random rows, and a row not in memory costs a disk read (Qwen38NGramEmbedding.preload).
NGRAM_PRELOAD_ENV = "QWEN38_NGRAM_PRELOAD"
# The end of startup (the traced decode warm-up of the generator / vLLM wrapper, the bench before its timed runs) waits
# at most this long for the preload to finish (Qwen38FlashNextModel.wait_for_ngram_preload); 0: no wait. A preload still
# running then only warns: lookups of rows not read yet go to the disk.
NGRAM_PRELOAD_WAIT_ENV = "QWEN38_NGRAM_PRELOAD_WAIT_S"
# A prefill's PLE n-gram lookups started one pass (slot prefill) or one step (row split) ahead on a thread, while the
# pass before is issued: the prompt's tokens are known before its passes run (Qwen38FlashNextModel._ngram_ahead). Off
# (the default): every lookup when its layer asks for it. Off by default because the prefill did not get faster with it:
# the wait on the lookups goes away, but the lookup thread competes with the host thread issuing the passes, which is
# what limits the prefill.
NGRAM_LOOKUP_AHEAD_ENV = "QWEN38_NGRAM_LOOKUP_AHEAD"
# The decode block boundaries (TP reduce + hyper-connection write + next read) through tt/fused/boundary.py
# (DecodeBoundary); it composes the fused hyper-connection programs, so it needs QWEN38_FUSED_HC=1.
FUSED_BOUNDARY_ENV = "QWEN38_FUSED_BOUNDARY"
ASYNC_TP_REDUCE_ENV = "QWEN38_ASYNC_TP_REDUCE"
ROW_SPLIT_ENV = "QWEN38_ROW_SPLIT"
SLOT_PREFILL_CACHE_ENV = "QWEN38_SLOT_PREFILL_CACHE"
SLOT_PREFILL_CACHE_C32_ENV = "QWEN38_PREFILL_CACHE_C32"
SLOT_PREFILL_CACHE_C32_LENGTHS_ENV = "QWEN38_PREFILL_CACHE_C32_LENGTHS"

SLOT_PREFILL_TRACE_LENGTHS = (128, 256, 512, 1024, 1152, 2048)
SPLIT_MIN_TOKENS_ENV = "QWEN38_SPLIT_MIN_TOKENS"
SPLIT_KEEP_SNAPSHOTS_S_ENV = "QWEN38_SPLIT_KEEP_SNAPSHOTS_S"
SPLIT_KEEP_MAX_EXTRA_S_ENV = "QWEN38_SPLIT_KEEP_MAX_EXTRA_S"
SPLIT_KEEP_REUSE_ENV = "QWEN38_SPLIT_KEEP_REUSE"
# The largest free DRAM block per chip the start-up split capture leaves for serving (RunConfig.serving_dram_headroom_mb).
SERVING_DRAM_HEADROOM_MB_ENV = "QWEN38_SERVING_DRAM_HEADROOM_MB"
# Diagnostic: after every served prefill, the device tensors the model holds, by attribute (RunConfig.dram_census).
DRAM_CENSUS_ENV = "QWEN38_DRAM_CENSUS"
TRACE_REGION_SIZE_ENV = "QWEN38_TRACE_REGION_SIZE"
HF_OVERRIDES_ENV = "QWEN38_HF_OVERRIDES"
# The position count the YaRN correction range is computed from, as a multiple of the override's
# original_max_position_embeddings (the range: the dims whose frequency is blended between the plain one and the plain
# one / factor). vLLM's MRotaryEmbedding enlarges the positions it is given 4 times for its cos / sin cache and its
# YaRN reads the enlarged count, so the served override (factor 4 over 262,144) gives dims (16, 24) there. HF
# Transformers computes the range from original_max_position_embeddings itself: (14, 22). The two differ in inv_freq of
# dims 15-23, at every context length. 4 by default: the GPU references were served by vLLM 0.30. 1 is HF's range
# (from 0.32 on vLLM has the multiple as mrope_positions_factor and passes 1 unless video pruning is on).
MROPE_POSITIONS_FACTOR_ENV = "QWEN38_MROPE_POSITIONS_FACTOR"
MROPE_POSITIONS_FACTORS = (1, 4)
# Device token feedback: the decode step's greedy ids merged on device and fed to the next step through one token-id
# tensor every QSA width's trace shares; the host writes ids only when they differ (RunConfig.device_token_feedback).
DEVICE_TOKEN_FEEDBACK_ENV = "QWEN38_DEVICE_TOKEN_FEEDBACK"
# Sampled decode tokens drawn on device from the candidates (RunConfig.device_sampling, off by default: see there).
DEVICE_SAMPLING_ENV = "QWEN38_DEVICE_SAMPLING"
# The sparse prefill MoE's token transport through dispatch_fabric2d / combine_fabric2d (MoEConfig.sparse_fabric2d). Its
# ops need larger fabric packets than the default, so the mesh must be opened with sparse_moe.fabric2d_router_config()
# (demo.open_galaxy does; vllm-tt-plugin takes it from Qwen38FlashNextForCausalLM.fabric_router_config).
SPARSE_FABRIC2D_ENV = "QWEN38_SPARSE_FABRIC2D"
# The fabric packet payload demo.open_galaxy opens the mesh with, overriding the one the fabric-2D MoE needs: an
# experiment switch (e.g. to measure the larger packets alone), unset normally.
FABRIC_PAYLOAD_BYTES_ENV = "QWEN38_FABRIC_PAYLOAD_BYTES"
# Program configs for the skinny decode matmuls from tt/matmul_configs.py (DECODE_CONFIGS) instead of the default
# matmul program (the MoE, QSA indexer, GDN and one-user-per-chip attention projections); prefill keeps the default.
DECODE_MATMUL_CONFIGS_ENV = "QWEN38_DECODE_MATMUL_CONFIGS"
# The sampling candidates of a decode step from the LM-head candidate programs (tt/lm_head_topk.py LMCandidatesOp)
# instead of the typecast / pad / bf16 top-k / typecast / untilize / gather chain (RunConfig.fused_candidates).
FUSED_CANDIDATES_ENV = "QWEN38_FUSED_CANDIDATES"
GDN_STATE_BF16_ENV = "QWEN35_GDN_STATE_BF16"
GDN_DECODE_BF16_ENV = "QWEN35_GDN_DECODE_BF16"
# Prefix caching on the vLLM server (tt/prefix_cache.py), opt-in until it is validated on the Galaxy: the vLLM wrapper
# declares it to vllm-tt-plugin and gives the model a pool of PREFIX_CACHE_SNAPSHOTS GDN / PLE state snapshots per user
# (DRAM per chip: the model logs it).
PREFIX_CACHE_ENV = "QWEN38_PREFIX_CACHE"
PREFIX_CACHE_SNAPSHOTS_ENV = "QWEN38_PREFIX_CACHE_SNAPSHOTS"
# Speculative verify steps run the GDN recurrence of all k + 1 inputs in one program that keeps every prefix state in a
# slot (tt/fused/gdn_verify.py, tt/gdn_slots.py), instead of k + 1 gdn_decode calls, state snapshots and a commit.
# On by default since the 48-layer Galaxy bench passed with it (2026-11-26, real checkpoint, ISL 1024, batch 32, MTP):
# one extra verify input costs ~3 ms per step on device (the step-per-input path ~29 ms), and the GDN verify kernels
# are bitwise equal to gdn_decode (2026-11-24); the 4-layer stack with the PLE / attention rows on equals off.
SPEC_GDN_SCAN_ENV = "QWEN38_SPEC_GDN_SCAN"
# A traced speculative step merges its greedy ids on device (needs device_token_feedback, whose merge it uses): the
# verify trace copies its picks into the MTP head's ids, so the MTP replay follows the verify replay without a host
# read and write between them, and the MTP draft chain feeds itself (each depth merges its drafts on device, the next
# depth embeds them; tt/spec_trace.py DeviceChain). One wait and small id reads per step instead of a wait, a
# candidate read and a host merge for the picks, the drafts and every chain depth.
SPEC_DEVICE_FEEDBACK_ENV = "QWEN38_SPEC_DEVICE_FEEDBACK"
# Served speculative decoding (vLLM --speculative-config, tt/spec_serving.py): how each verify step's width is chosen
# among the widths up to vLLM's num_speculative_tokens k. Unset: every step at k. "cost": SpecPolicy over 2..k on the
# StepCost estimates (tt/spec_policy.py). A k-by-live-users spec such as "1-8:3,9-32:2" (KByLive; widths >= 2, the
# MTP chain of a width-1 step does not exist). Speculative serving itself is off unless the server passes a
# --speculative-config (the serving spec decides it, not this switch).
SPEC_POLICY_ENV = "QWEN38_SPEC_POLICY"
# Sampled speculative steps as the greedy step with shared Gumbel noise (TEN-146, tt/gumbel_coupling.py;
# RunConfig.spec_gumbel): the verify rows' and the MTP head's picks are drawn on device with noise keyed by (request,
# absolute token index), the greedy accept and deferred chain run unchanged, one read per step.
SPEC_GUMBEL_ENV = "QWEN38_SPEC_GUMBEL"
# The Gumbel-coupled sampled heads (verify and MTP-verify rows) keep 32 candidates per chip instead of
# CANDIDATES_PER_CHIP (64) (RunConfig.spec_candidates_32).
SPEC_CANDIDATES_32_ENV = "QWEN38_SPEC_CANDIDATES_32"
# The one-user-per-chip attention's decode KV write takes each KV head from the head-transposed k / v [1, NKV, B, HD]
# (a whole-tile slice on dim 1) instead of slicing head g out of [1, B, NKV, HD] on dim 2, which for head 1 is not tile
# aligned (an untilize / slice / tilize per tensor, ~29 us per attention layer [M, phase97 profile]). On by default (an
# optimization, bitwise the same rows); off is the old path, for comparing the two on the Galaxy.
KV_WRITE_TRANSPOSED_ENV = "QWEN38_KV_WRITE_TRANSPOSED"
# The MTP draft head's fuse (Task 143, tt/mtp.py): its two rms_norms and two fc linears on HiFi4 with fp32
# accumulation (tt/moe.py COMPUTE_HIFI4) instead of ttnn's default arithmetic (rms_norm HiFi4 without fp32
# accumulation, the bf16 linears HiFi2 with bf16 partial sums). The weights stay bf16, so no cache change, and the target
# verifies every draft, so the outputs do not depend on it. On by default: on the Galaxy (11-27, random weights) the
# fuse's PCC against the fp32 CPU fuse rose from 0.99992 to 0.99999 and its max error fell from ~0.18 to ~0.036, at no
# measurable cost on the 48-layer speculative bench (k = 3: 40.7 vs 40.5 ms/token per user, within run-to-run noise;
# depth-1 acceptance 0.837 vs 0.825). Off is the old arithmetic, for comparing the two.
MTP_FUSE_HIFI4_ENV = "QWEN38_MTP_FUSE_HIFI4"
# A traced speculative step with the accept on device (SPEC_ACCEPT_ON_DEVICE_ENV) enqueues the accept trace and the MTP
# draft chain right behind the verify and MTP replays, then reads the picks and drafts on a second command queue
# (slots.READ_CQ) behind an event recorded after the MTP replay (tt/spec_trace.py). The device starts the accept
# without waiting for the host's read and chain enqueue; a read on the replays' own queue would wait for the chain too.
# Needs a mesh opened with two command queues (command_queues: demo.open_galaxy and tests/galaxy.py ask for them); on a
# mesh with one (vllm-tt-plugin today) the step keeps the read-then-enqueue order. On (an optimization). With the
# accept on device also on (its default), every entry point here opens the mesh with two command queues, plain decode
# included; the second queue is used only by these reads.
SPEC_READ_CQ_ENV = "QWEN38_SPEC_READ_CQ"
# Row-replicated id reads (Qwen38FlashNextModel._row_chips_host) as ONE read of the whole mesh tensor, each row's values
# taken from its column-0 chip on the host, instead of one blocking read per mesh row (RunConfig.row_read_mesh).
ROW_READ_MESH_ENV = "QWEN38_ROW_READ_MESH"
# A traced plain decode step reads its greedy ids on the second command queue (READ_CQ) once its replay is done, not
# behind the next step's position inputs written ahead on DECODE_CQ (RunConfig.plain_read_cq).
PLAIN_READ_CQ_ENV = "QWEN38_PLAIN_READ_CQ"
# The accept on device of a traced speculative step (tt/accept_device.py; tt/model.py reads it, its default and the
# reason): command_queues reads it too, to open the second queue only when a step can use it.
SPEC_ACCEPT_ON_DEVICE_ENV = "QWEN38_SPEC_ACCEPT_ON_DEVICE"
# A verify step's PLE n-gram embeddings in their own bf16 row per mesh row (tt/slots.py VerifyInputs, tt/model.py
# verify_inputs) instead of as fp32 bit patterns inside the uint32 token row: half the bytes, no fp32 conversion and
# 32-bit packing on the host, and the device takes them as they are (no bitcast + typecast per input set). Only with
# the row token rows (the default). On by default (an optimization, the same bf16 values reach the PLE layer); off is
# the old layout, for comparing the two on the Galaxy.
VERIFY_NGRAM_BF16_ENV = "QWEN38_VERIFY_NGRAM_BF16"
# TEN-150: a speculative verify step's host inputs as ONE per-chip uint32 row (tt/slots.py VerifyChipRowLayout): every
# input set's state row, the row's token ids and only the chip's own user's n-gram embeddings (gathered along the mesh
# row on device, once for every set), filled in place in a persistent host buffer whose host tensor is borrowed, not
# built (PersistentChipRows). One host-to-device write per step instead of two, ~4x fewer bytes, no host tensor
# construction. On by default: the unpacked inputs are bitwise the old ones (host emulation in
# tests/test_speculative.py; Galaxy check tests/test_galaxy_verify_inputs.py chip-rows). Off is the old layout (per-chip
# position rows + row token rows, QWEN38_VERIFY_ROW_TOKENS), for comparing the two on the Galaxy.
VERIFY_CHIP_ROWS_ENV = "QWEN38_VERIFY_CHIP_ROWS"
# TEN-151: a verify pass's GDN recurrence inputs (tt/gdn.py verify_rows_inputs) cast to fp32 once per layer (the conv
# output, before q / k / v are cut and repeated) instead of five casts over the pass's rows, the held-user gate writing
# beta and g as fp32 directly. On by default: bitwise the same inputs (a cast is per element and exact, the rest only
# moves values; tests/test_gdn_verify_rows.py), so verify == plain decode stays bitwise (Galaxy check
# test_galaxy_verify_drift). Off is the five casts, for comparing the two on the Galaxy.
VERIFY_GDN_CAST_ONCE_ENV = "QWEN38_VERIFY_GDN_CAST_ONCE"
# TEN-163: a verify pass's GDN body as ONE program (tt/fused/gdn_rows_scan.py, a port of upstream Flash-Next's
# gdn_rows_scan): conv + SiLU, the beta / g gates, the recurrence into the prefix slots (gdn_verify's grouped body, held
# users at beta = g = 0) and the gated RMSNorm * gate(z), from the unsliced qkvzab projection to the out projection's
# input; only the conv window's start / commit (data moves) stay ttnn ops. Replaces the conv, verify_rows_inputs,
# gdn_verify, rms_norm and gate programs of the scan path (Qwen38GatedDeltaNet._verify_rows_scan; needs
# QWEN38_SPEC_GDN_SCAN and QWEN38_FUSED_PROJ, else the chain runs). Plain decode is unchanged.
# On by default. Not bitwise vs the chain (the conv sum rounds to bf16 once instead of after every tap, the gated norm
# sums in its own order and writes bf16 rows); on the Galaxy one layer matches the chain (tests/test_galaxy_gdn_rows_scan
# .py, 2026-12-01: PCC >= 0.99995 at k = 0..3, held users bit for bit, 9.1 -> 4.2 ms eager at k = 3) and the 48-layer
# bench_spec (sampled, k = 3, 2026-12-01) keeps the acceptance per depth (0.833 / 0.796 / 0.487 off, 0.829 / 0.802 /
# 0.518 on) with the verify step 93.3 -> 88.2 ms (48.4 -> 42.3 ms / token).
# QWEN38_VERIFY_GDN_ROWS_SCAN=0: the chain.
VERIFY_GDN_ROWS_SCAN_ENV = "QWEN38_VERIFY_GDN_ROWS_SCAN"
# TEN-151: the PLE layer's conv in decode and in a verify pass as a tap chain on packed rows (tt/ple_slots.py
# ple_tap_conv: time-major row-major rows, one contiguous slice per tap, multiply + mac over the 4 taps) instead of the
# masked-window sum over [rows, 1, L + 1 -> 32, C] fp32 windows built by tile cuts at row offsets (the verify pass's PLE
# extra, ~0.35 ms per verify row). Plain decode and the verify rows run the same chain, so verify == plain stays
# bitwise (tests/test_ple_verify_rows.py; Galaxy: test_galaxy_verify_drift).
# OFF by default, against the ship-on rule, because it changes the generated text and its accuracy is not checked yet:
# the chain adds the 4 tap products in its own fp32 order (multiply, then mac by mac) where the window form sums the
# masked window in the reduction's order. Galaxy 2026-11-30 (48 layers, real checkpoint, ISL 1024, OSL 64, batch 32,
# greedy): speculative users stay identical to plain decode (32/32), but plain decode's tokens differ from the window
# form's for 17 of 32 users (2 from the second token); verify step -0.8 ms (82.7 -> 81.9), mean acceptance 0.527 ->
# 0.523 (different text). Turn it on once both forms' PLE conv output on device is compared with an fp64 reference
# on real activations and the chain is at least as close as the window form.
PLE_TAP_CHAIN_ENV = "QWEN38_PLE_TAP_CHAIN"
# The QSA indexer's decode / verify block scores (TEN-149, tt/slot_attention.py SlotQSAIndexer._fast_block_scores): two
# matmuls split over every core along the width (the stacked heads against the block cache, relu fused; then a 0 / 1
# head-sum matrix times those scores), then the same scale, mask, bf16 cast and top-k. Off: one default-program matmul,
# a relu pass, a reshape of the fp32 scores to [1, n_heads, n, width] (4 tile rows) and ttnn.sum over the heads (a fill,
# a transpose, a reduce and a transpose back), ~3x the DRAM traffic of the scores (2.38 ms per verify layer at width
# 131,072, 512K context, Galaxy 2026-11-28). The same arithmetic: each head's score is the same matmul + relu, and
# the head sum adds the same fp32 values (the FPU reads them as TF32 in both: the stacked path's reduce, the head-sum
# matmul here), heads in the same order; only the FPU's internal accumulation of those 4 terms could round differently
# (one fp32 ulp, before the bf16 cast). On by default (new optimizations ship on); the Galaxy test checks the
# selection against the stacked path on the Galaxy at 128K and 1M (test_galaxy_verify_long_context.py
# test_fast_scores_same_selection). Off is the stacked path, for comparing the two.
QSA_FAST_SCORES_ENV = "QWEN38_QSA_FAST_SCORES"

# Every variable this module reads: no other Flash-Next code may read them.
SWITCH_ENVS = (
    GDN_DECODE_FUSED_ENV,
    GDN_CONV_FUSED_ENV,
    GDN_NORM_FUSED_ENV,
    GDN_DRAM_READERS_ENV,
    SPARSE_PREFILL_ENV,
    SPARSE_MIN_TOKENS_ENV,
    BATCH_POST_COMBINE_ENV,
    MULTICORE_ROUTER_ENV,
    FUSED_SHARED_EXPERT_ENV,
    FUSED_HC_ENV,
    FUSED_HC_PREFILL_ENV,
    HC_READ_V2_ENV,
    MOE_DECODE_L1_ENV,
    MOE_DECODE_GLUE_ENV,
    FUSED_ROUTER_TAIL_ENV,
    MOE_EXPERT_WEIGHTS_ENV,
    MOE_FUSED_KSUM_ENV,
    MOE_ACTIVE_EXPERTS_ENV,
    MOE_KSUM_RM_WEIGHTS_ENV,
    FUSED_PROJ_ENV,
    NGRAM_PRELOAD_ENV,
    NGRAM_PRELOAD_WAIT_ENV,
    NGRAM_LOOKUP_AHEAD_ENV,
    FUSED_BOUNDARY_ENV,
    ASYNC_TP_REDUCE_ENV,
    ROW_SPLIT_ENV,
    SLOT_PREFILL_CACHE_ENV,
    SLOT_PREFILL_CACHE_C32_ENV,
    SLOT_PREFILL_CACHE_C32_LENGTHS_ENV,
    SPLIT_MIN_TOKENS_ENV,
    SPLIT_KEEP_SNAPSHOTS_S_ENV,
    SPLIT_KEEP_MAX_EXTRA_S_ENV,
    SPLIT_KEEP_REUSE_ENV,
    SERVING_DRAM_HEADROOM_MB_ENV,
    DRAM_CENSUS_ENV,
    TRACE_REGION_SIZE_ENV,
    HF_OVERRIDES_ENV,
    MROPE_POSITIONS_FACTOR_ENV,
    GDN_STATE_BF16_ENV,
    GDN_DECODE_BF16_ENV,
    SPARSE_FABRIC2D_ENV,
    FABRIC_PAYLOAD_BYTES_ENV,
    PREFIX_CACHE_ENV,
    PREFIX_CACHE_SNAPSHOTS_ENV,
    DECODE_MATMUL_CONFIGS_ENV,
    FUSED_CANDIDATES_ENV,
    DEVICE_TOKEN_FEEDBACK_ENV,
    DEVICE_SAMPLING_ENV,
    SPEC_GDN_SCAN_ENV,
    SPEC_DEVICE_FEEDBACK_ENV,
    SPEC_POLICY_ENV,
    SPEC_GUMBEL_ENV,
    SPEC_CANDIDATES_32_ENV,
    KV_WRITE_TRANSPOSED_ENV,
    MTP_FUSE_HIFI4_ENV,
    SPEC_READ_CQ_ENV,
    VERIFY_NGRAM_BF16_ENV,
    ROW_READ_MESH_ENV,
    PLAIN_READ_CQ_ENV,
    VERIFY_CHIP_ROWS_ENV,
    VERIFY_GDN_CAST_ONCE_ENV,
    VERIFY_GDN_ROWS_SCAN_ENV,
    PLE_TAP_CHAIN_ENV,
    QSA_FAST_SCORES_ENV,
)

# The model card's YaRN (factor 4 over 262,144 positions = 1,048,576), as the serving spec's --hf-overrides.
DEFAULT_HF_OVERRIDES = (
    '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], '
    '"rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, '
    '"original_max_position_embeddings": 262144}}}'
)
# QWEN38_HF_OVERRIDES=none: config.json's RoPE (plain, 262,144 positions), e.g. to compare with the checkpoint as shipped.
HF_OVERRIDES_NONE = "none"
DEFAULT_MROPE_POSITIONS_FACTOR = 4

# 700 MB: the decode traces of every QSA width a 200K context can take (75-83 MiB per width, 655 MiB for the 8 widths,
# measured 2026-11-09), as the serving spec reserves (tt-inference-server override_tt_config trace_region_size).
# TODO: check the size for a 1M context: 10 widths (512 .. 262144), ~850 MiB or more.
DEFAULT_TRACE_REGION_SIZE = 700 << 20

DEFAULT_PREFIX_SNAPSHOTS = 4

# On by default: a decode step whose n-gram rows are not in the page cache reads them from disk (cold lookup median
# 110 ms per step, p90 467 ms, vs 7 ms warm), far above the decode step budget. The preload starts when the model is
# built, so the weight load and the warm-up (~20 min for the server) overlap it, and the wait at the end is normally
# short. 300 s: a bound, not an estimate (95.4 GiB read in 300 s = 325 MiB/s, well below a local NVMe array); a wait
# that long means a slow disk or page-cache pressure, which the warning reports with the progress.
# TODO: replace the bound's basis with the measured preload time (tests/benchmark_ngram_preload.py on the Galaxy host).
DEFAULT_NGRAM_PRELOAD_WAIT_S = 300


def _interpolate(points, x):
    """Linear interpolation over points ((x, y), ...); below them the first holds. Past them the last two extrapolate
    conservatively: the larger of the linear and the power-law (y ~ x^k through both) estimates. A cost that grows
    faster than linear (the row split: attention is quadratic, 2.6x from 128K to 256K) keeps that growth, and no
    estimate falls below the linear one."""
    points = sorted(points)
    if len(points) == 1 or x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = points[-2:]
    linear = y1 + (y1 - y0) * (x - x1) / (x1 - x0)
    if min(x0, y0, y1) <= 0:
        return linear
    return max(linear, y1 * (x / x1) ** (math.log(y1 / y0) / math.log(x1 / x0)))


def interpolate_cost(table, tokens, step):
    """Seconds of a prefill of `tokens` from a cost table ((tokens, seconds), ... ascending). Both paths run whole
    passes of `step` tokens (fewer only in the first one), so past the first step the tokens are rounded up to whole
    steps before the linear interpolation; past the table the last two points extrapolate, below it the first point
    holds."""
    if tokens > step:
        tokens = -(-tokens // step) * step
    return _interpolate(table, tokens)


@dataclass(frozen=True)
class PrefillPathCosts:
    """Warm seconds of the two prefill paths of a request alone (concurrency 1) with a prefix-snapshot hit:
    - resume (prefill_slots from the snapshot), by the snapshot's position and the prompt's tokens left after it:
      ((position, ((tokens left, seconds), ...)), ...). A pass attends to everything before it, so the deeper the
      snapshot, the dearer each pass; between positions (and past them) the estimate is linear in the position.
    - row split (prefill_slot_split, which recomputes the whole prompt and drops every snapshot), by the prompt's
      tokens: ((tokens, seconds), ...).
    - snapshot: seconds of the snapshot_slot a split conversation turn adds between its split and its resume.
    The vLLM wrapper splits only when the split is estimated faster (Qwen38FlashNextForCausalLM.use_row_split)."""

    resume: tuple
    split: tuple
    snapshot: float = 0.0

    def t_resume(self, position, tokens_left, prefill_chunk):
        """A resume from `position` runs passes of prefill_chunk tokens (model.prefill_chunk)."""
        by_position = [(q, interpolate_cost(table, tokens_left, prefill_chunk)) for q, table in self.resume]
        return _interpolate(by_position, position)

    def t_split(self, n, split_step):
        """A row-split step covers split_step tokens (all rows: rows * model.split_chunk)."""
        return interpolate_cost(self.split, n, split_step)


# Medians of warm runs of perf/prefill_path_timing.py on the Galaxy (g12blx02, 48 layers, defaults of this module,
# prefill_chunk 1024, split step 8 x 2048), 2026-11-22: up to 4096 tokens left and splits up to 64K at max_seq_len
# 98304 (3 runs each), the rest at max_seq_len 294912 (2 runs each); 2026-11-23: snapshots at 192K and 256K at
# max_seq_len 311296 (2 runs each; its repeats of 128K and the 256K split matched within 0.1 s). A resume pass of 1024
# tokens costs ~2.83 s from a snapshot at 8K, ~3.41 s at 64K, ~4.36 s at 128K and 192K and ~4.5 s at 256K; a split
# ~5.4 s per 16K step up to 16K, ~12.8 s at 64K, ~26.4 s at 128K and ~69.6 s at 256K. Past 256K the split is
# extrapolated by its measured growth (x^1.4 from 128K to 256K: ~184 s at 512K, ~484 s at 1M), not linearly (156 s,
# 243 s): a split estimated too cheap would be taken over a faster resume and drop every snapshot.
PREFILL_PATH_COSTS = PrefillPathCosts(
    resume=(
        (8192, ((128, 3.05), (256, 3.07), (512, 3.20), (1024, 3.28), (2048, 6.09), (4096, 11.75), (16384, 45.75))),
        (65536, ((1024, 3.89), (4096, 14.12), (16384, 55.11))),
        (131072, ((1024, 4.82), (4096, 17.90), (16384, 70.25))),
        (196608, ((1024, 4.83), (4096, 17.92), (16384, 70.37))),
        (262144, ((1024, 4.98), (4096, 18.53), (16384, 72.93))),
    ),
    split=((4096, 5.44), (8192, 5.37), (16384, 5.45), (32768, 7.91), (65536, 12.79), (131072, 26.41), (262144, 69.62)),
    # The split conversation turns of perf/conversation_prefill_timing.py (2026-11-22) took 12.05 s at 34K and 31.38 s
    # at 133K, against 11.59 s and 32.11 s for the plain split of the same prompt plus the measured resume pass: the
    # snapshot and its host work cost at most ~0.5 s (within run-to-run noise). Counted as 0.5 s until
    # perf/prefill_path_timing.py's snapshot timing replaces it; counting it makes the split turn dearer, so near the
    # boundary the resume (which keeps the snapshots) wins.
    snapshot=0.5,
)


def _environ(environ):
    return os.environ if environ is None else environ


def env_flag(name, default=False, environ=None):
    """A 0/1 switch. Anything else raises: a typo must not silently run the other path."""
    raw = _environ(environ).get(name)
    if raw is None or raw == "":
        return default
    if raw not in ("0", "1"):
        raise ValueError(f"{name}={raw!r}: expected 0 or 1")
    return raw == "1"


def served_spec_policy(environ=None):
    """SPEC_POLICY_ENV checked: '' (unset or 'none'), 'cost' or a k-by-live-users spec whose widths are all >= 2."""
    value = (_environ(environ).get(SPEC_POLICY_ENV) or "").strip()
    if value in ("", "none"):
        return ""
    if value == "cost":
        return value
    from models.demos.qwen38_flash_next.tt.spec_policy import parse_k_by_live

    try:
        widths = set(parse_k_by_live(value).values())
    except (AssertionError, ValueError) as e:
        raise ValueError(f"{SPEC_POLICY_ENV}={value!r}: 'cost' or a spec like '1-8:3,9-32:2' ({e})") from None
    if min(widths) < 2:
        raise ValueError(
            f"{SPEC_POLICY_ENV}={value!r}: served MTP steps need widths >= 2 (no chain after a width-1 step, and width "
            "0, a plain step inside speculative serving, is not wired)"
        )
    return value


def env_int(name, default, environ=None):
    """An integer setting: the default when unset. Set but empty or not an integer raises: an empty value is a
    mistake in the launch line, not a request for the default."""
    raw = _environ(environ).get(name)
    if raw is None:
        return default
    if not raw.strip():
        raise ValueError(f"{name} is set but empty: unset it for the default ({default})")
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected an integer") from None


def slot_prefill_c32_trace_lengths(environ=None):
    """Supported physical lengths for full-mesh prefill trace capture."""
    raw = _environ(environ).get(SLOT_PREFILL_CACHE_C32_LENGTHS_ENV)
    if raw is None:
        return SLOT_PREFILL_TRACE_LENGTHS

    try:
        lengths = tuple(sorted(set(int(value.strip()) for value in raw.split(","))))
    except ValueError:
        raise ValueError(
            f"{SLOT_PREFILL_CACHE_C32_LENGTHS_ENV}={raw!r}: " "expected comma-separated integer lengths"
        ) from None

    if not lengths or any(n not in SLOT_PREFILL_TRACE_LENGTHS for n in lengths):
        raise ValueError(
            f"{SLOT_PREFILL_CACHE_C32_LENGTHS_ENV}={raw!r}: " f"expected lengths from {SLOT_PREFILL_TRACE_LENGTHS}"
        )

    return lengths


def expert_weights(environ=None):
    """The routed experts' weight format (QWEN38_MOE_EXPERT_WEIGHTS), bfp4 when unset; another value raises."""
    raw = _environ(environ).get(MOE_EXPERT_WEIGHTS_ENV) or "bfp4"
    if raw not in EXPERT_WEIGHT_FORMATS:
        raise ValueError(f"{MOE_EXPERT_WEIGHTS_ENV}={raw!r}: expected one of {', '.join(EXPERT_WEIGHT_FORMATS)}")
    return raw


def hf_overrides(environ=None):
    """The QWEN38_HF_OVERRIDES value as set (the JSON of vLLM's --hf-overrides, or 'none'), None when unset."""
    return _environ(environ).get(HF_OVERRIDES_ENV) or None


def run_hf_overrides(environ=None):
    """The RoPE overrides of a run without vLLM -> (JSON or None, source): QWEN38_HF_OVERRIDES when set ('none': no
    override, config.json's RoPE), else the model card's YaRN (DEFAULT_HF_OVERRIDES), as the server runs."""
    raw = hf_overrides(environ)
    if raw is None:
        return DEFAULT_HF_OVERRIDES, "run_config"
    if raw.strip().lower() == HF_OVERRIDES_NONE:
        return None, "config.json"
    return raw, HF_OVERRIDES_ENV


def mrope_positions_factor(environ=None):
    """The multiple of original_max_position_embeddings the YaRN correction range is computed from
    (QWEN38_MROPE_POSITIONS_FACTOR): 4 when unset, or 1; another value raises."""
    n = env_int(MROPE_POSITIONS_FACTOR_ENV, DEFAULT_MROPE_POSITIONS_FACTOR, environ)
    if n not in MROPE_POSITIONS_FACTORS:
        raise ValueError(f"{MROPE_POSITIONS_FACTOR_ENV}={n}: expected 4 (vLLM's range, the default) or 1 (HF's)")
    return n


def trace_region_size(environ=None):
    """Bytes of the trace region the mesh opens with for the traced decode (QWEN38_TRACE_REGION_SIZE)."""
    raw = _environ(environ).get(TRACE_REGION_SIZE_ENV)
    return DEFAULT_TRACE_REGION_SIZE if not raw else int(raw)


def fabric_payload_bytes(environ=None):
    """The fabric packet payload set by QWEN38_FABRIC_PAYLOAD_BYTES (bytes), None when unset."""
    raw = _environ(environ).get(FABRIC_PAYLOAD_BYTES_ENV)
    return int(raw) if raw else None


def prefix_cache(environ=None):
    """Prefix caching on the vLLM server (QWEN38_PREFIX_CACHE), off by default."""
    return env_flag(PREFIX_CACHE_ENV, environ=environ)


def prefix_snapshots(environ=None):
    """GDN / PLE state snapshots per user with prefix caching (QWEN38_PREFIX_CACHE_SNAPSHOTS); at least one."""
    raw = _environ(environ).get(PREFIX_CACHE_SNAPSHOTS_ENV)
    n = DEFAULT_PREFIX_SNAPSHOTS if not raw else int(raw)
    if n < 1:
        raise ValueError(f"{PREFIX_CACHE_SNAPSHOTS_ENV}={n}: prefix caching needs at least one snapshot per user")
    return n


def gdn_dram_readers(environ=None):
    """Readers per DRAM bank of the DRAM-sharded GDN in-proj (QWEN38_GDN_DRAM_READERS, 1-3), None when unset."""
    raw = _environ(environ).get(GDN_DRAM_READERS_ENV)
    n = int(raw) if raw else None
    if n not in (None, 1, 2, 3):
        raise ValueError(f"{GDN_DRAM_READERS_ENV}={n}: expected 1-3 readers per DRAM bank")
    return n


def gdn_state_bf16(environ=None):
    """bf16 GDN recurrent state (QWEN35_GDN_STATE_BF16), read as the inherited qwen36 GDN reads it."""
    return env_flag(GDN_STATE_BF16_ENV, environ=environ)


def gdn_decode_bf16(environ=None):
    """bf16 math in the unfused GDN decode (QWEN35_GDN_DECODE_BF16), read as the inherited qwen36 GDN reads it."""
    return env_flag(GDN_DECODE_BF16_ENV, environ=environ)


@dataclass(frozen=True)
class RunConfig:
    """The switches a model is built with. Defaults are what every entry point runs without any variable set."""

    gdn_decode_fused: bool = True
    # With gdn_decode_fused: the GDN decode conv as gdn_conv_decode and gdn_decode_qkv (GDN_CONV_FUSED_ENV).
    gdn_conv_fused: bool = True
    # With gdn_conv_fused: the output norm and gate as gdn_rms_norm_gated (GDN_NORM_FUSED_ENV).
    gdn_norm_fused: bool = True
    # The GDN input projection as a DRAM-sharded decode matmul, this many readers per DRAM bank; None: interleaved.
    gdn_dram_readers: int | None = None
    # The routed experts of a prefill pass run sparsely (tt/sparse_moe.py) from SPARSE_MIN_TOKENS_PER_ROW tokens per
    # row, in both layouts; shorter passes and decode stay dense.
    sparse_prefill: bool = True
    sparse_min_tokens: int = 1024  # SPARSE_MIN_TOKENS_PER_ROW (tt/sparse_moe.py)
    # Opt-in: kernel speedup is validated, but full-model TTFT
    # improvement has not been demonstrated; batching also uses more L1.
    batch_post_combine: bool = False
    multicore_router: bool = True
    fused_shared_expert: bool = True
    # The hyper-connection read / write of a decode step as 3 fused programs instead of ~33 ttnn ops (TEN-80); prefill
    # has its own switch, fused_hc_prefill. hc_read_v2: the decode read as one program instead of two (Task 137).
    fused_hc: bool = True
    fused_hc_prefill: bool = True
    hc_read_v2: bool = True
    moe_decode_l1: bool = True
    moe_decode_glue: bool = True
    fused_router_tail: bool = True
    moe_expert_weights: str = "bfp4"
    moe_fused_ksum: bool = True
    moe_active_experts: bool = True
    # On: one tilize program fewer per MoE layer, bitwise the same sum (MOE_KSUM_RM_WEIGHTS_ENV above). The Galaxy
    # Galaxy 2026-11-29: the MoE output bitwise equal off / on, traced layer -5.2 us.
    moe_ksum_rm_weights: bool = True
    fused_projections: bool = True
    ngram_preload: bool = True
    ngram_preload_wait_s: int = DEFAULT_NGRAM_PRELOAD_WAIT_S
    ngram_lookup_ahead: bool = False
    # Off: the fused_write stage (tt/fused/boundary.py) is checked at boundary level only (match, trace replay); its
    # boundary profile (test_profile_boundary.py) and the 48-layer fused vs staged model test
    # (test_galaxy_boundary_model.py) have not run, so neither the gain nor how its 1-ulp residual rounding spreads over
    # 48 layers is known. TEN-122 runs both and turns it on if they pass and the profile shows a gain.
    fused_boundary: bool = False
    async_tp_reduce: bool = False
    # The vLLM wrapper's row-split prefill: one request alone, longer than split_min_tokens, on all 8 mesh rows.
    row_split: bool = True
    slot_prefill_cache: bool = False
    # Full-mesh cached prefill is opt-in until production validation.
    slot_prefill_cache_c32: bool = False
    slot_prefill_cache_c32_lengths: tuple[int, ...] = SLOT_PREFILL_TRACE_LENGTHS
    split_min_tokens: int = 2048  # PREFILL_CHUNK_TOKENS (tt/model.py)
    # With prefix caching, a row split overwrites every chip's KV. A request alone on the mesh that has a snapshot hit
    # (it can resume) does not split while other chips hold snapshots used (saved, resumed from, or their request
    # finished) in the last split_keep_snapshots_s seconds (a load whose requests come and go): it resumes, keeping
    # their cache. A request without a hit splits as before (resuming is not an option for it), and so does one when
    # the other chips' snapshots are older (another conversation, long done). 0: no snapshot is kept.
    split_keep_snapshots_s: float = 60.0
    # The most seconds a keep may add to the request against the split, whatever the kept snapshots are worth: the
    # request is alone on the mesh when it decides, but requests arriving meanwhile wait behind its slower prefill,
    # which the estimate does not see (vLLM's queue is not passed to the model). Keeps measured on highcache_50k
    # (2026-11-28) added ~3 s each. 0: never keep at a cost (only resumes that are faster anyway).
    split_keep_max_extra_s: float = 10.0
    # A kept snapshot is worth its rebuild cost times this many expected reuses while fresh, falling linearly with its
    # age to 0 at split_keep_snapshots_s (an older one is less likely to come back). 1.0 assumes a fresh one is
    # reused once; the keep statistics (resumes from kept snapshots per keep, perf/prefix_cache_load/parse_log.py)
    # measure it on a load, to calibrate. 0: snapshots weigh nothing (a keep only when the resume is faster anyway).
    split_keep_reuse: float = 1.0
    # The largest free DRAM block per chip (MiB) the start-up row-split capture leaves for serving: it stops before a
    # key that would leave less, plus what the decode / verify traces take after it
    # (Qwen38FlashNextModel.capture_split_traces). A served prefill allocates its buffers eagerly: a 32-user slot pass
    # of 1K tokens needs about 2.7 GiB per chip, one ~0.9 GB block of it for the sparse MoE's expert output alone, and
    # a prefill that does not find it ends the server. A captured key keeps its inputs and output (about 23 MiB per
    # chip), so at the 1M context, with about 6.5 GiB free after start-up, the check stops no key: it guards a
    # configuration with less DRAM to spare. 0: no check.
    serving_dram_headroom_mb: int = 4096
    # Diagnostic (off): after every served prefill, log the device tensors the model's objects hold, grouped by
    # attribute, and the change since the previous prefill (device_memory.device_tensor_census; walks the model's
    # objects, ~45 ms on the full model): to name what a prefill leaves allocated.
    dram_census: bool = False
    # The sparse prefill MoE's dispatch / combine through the fabric-2D ops (see SPARSE_FABRIC2D_ENV).
    # On: on the Galaxy with the full 48-layer model (ISL 8192, batch 32, traced) and through vLLM serving (concurrency
    # 32, ISL 8192), no hang since the combine reader's ring-deadlock fix (TEN-63). Every entry point must open the mesh
    # with sparse_moe.fabric2d_router_config(): demo.open_galaxy and tests/galaxy.py do; serving needs vllm-tt-plugin's
    # fabric_router_config hook (plugin PR #4), else the fabric-2D MoE cannot be built.
    sparse_fabric2d: bool = True
    # Decode matmuls on the configs of tt/matmul_configs.py (see DECODE_MATMUL_CONFIGS_ENV): the routed down projection,
    # router, QSA q/k and shared-expert matmuls (each bit-identical or at PCC >= 0.99999 against the default program),
    # and the GDN separate qkvz / out and attention k / v / out projections (PCC >= 0.9999). Each config was swept on
    # the Galaxy at its serving-decode shape; prefill keeps its configs, and so does the one-user-per-row layout
    # (tt/decoder_layer.py with_layout_decode_configs, projection_decode_configs).
    decode_matmul_configs: bool = True
    # TEN-115 2A: a sampled step's candidates (each chip's 64 best logits per user, index + exact fp32 value) from two
    # programs on the fp32 logits (tt/lm_head_topk.py LMCandidatesOp: per-core top-64 by exact fp32 order keys, then a
    # per-chip merge) instead of typecast, pad, bf16 top-64, typecast, untilize and gather. Same outputs (layout, dtype,
    # shape) for _candidates_host; the selection is exact in fp32 rather than bf16. On: Galaxy 2026-11-18, exact against
    # torch's stable top-64 on 32 chips and in a trace replay; per call 24.6 -> 2.6 ms traced (26.6 -> 4.3 ms eager +
    # read), 4-layer traced sampled step (T 1.0, top_k 20, top_p 0.95) 44.53 -> 21.84 ms vs 14.68 ms greedy
    # (tests/test_galaxy_lm_candidates.py). Through the 48 layers in the serving form (traced decode, mixed greedy /
    # sampled users, 1 / 8 / 32 active slots, prefix-cache resume): test_fused_candidates_serving_48_layers.
    fused_candidates: bool = True
    # Device token feedback (TEN-111): the decode step embeds its token ids from one persistent device tensor shared by
    # every QSA width's trace (slots.DecodeTokenIds), merges its greedy ids over the mesh row on device
    # (Qwen38FlashNextModel._resolve_greedy_device) and copies them there for the next step; the host reads back only
    # those ids (4 per chip instead of 2 candidates per user and chip) and writes ids only when the next step's differ
    # on an active lane (a sampled token, a user that joined). Off: the host merges the candidates and writes the ids
    # inside the packed token inputs of each width (token_pack) every step. The same tokens either way (the merge is
    # exact, ties to the lowest id); on by default (new optimizations ship on). Galaxy checks: test_device_greedy.py and
    # test_galaxy_slots.py::test_device_token_feedback_matches_host_tokens.
    # A step whose greedy ids are not read (logits, sampling) costs one more small write than off.
    device_token_feedback: bool = True
    # Device sampling (TEN-111 increment 1c, tt/device_sampling.py): a sampled request's token (temperature > 0,
    # top_k <= 32, no penalties, no logprobs) is drawn on device from the step's candidates and fed back like a greedy
    # one, so the host neither merges candidates nor draws nor writes ids; other requests keep the host sampler
    # (tt/sampling.py). Needs device_token_feedback (off with it). The tokens differ from the host sampler's (another
    # RNG); the distribution is vLLM's: since TEN-148 an fp32 Gumbel-max over the fp32-cut logits with host-written
    # noise (exact up to fp32 rounding in the host emulation), replacing ttnn.sampling (~1.2 % TV off vLLM at the
    # serving settings: approximate exp, bf16 uniform). OFF by default, against the ship-on rule, only until
    # tests/test_device_sampling.py::test_device_sampling_distribution_galaxy passes on the Galaxy (not run yet):
    # 32 users at T 1.0 / top_k 20 / top_p 0.95, 50,000 draws each, chi-square vs vLLM's distribution, with the old
    # draw rejected as the negative control. Turn it on when that test passes. Since TEN-146 the default draw is the
    # token-keyed one (device_sampling.DEFAULT_DRAW: the same Gumbel-max, the noise hashed per token id on device),
    # which that test now covers, and which makes a plain sampled step draw what a Gumbel-coupled speculative step
    # emits.
    device_sampling: bool = False
    # The verify-row paths of a verify step (SPEC_GDN_SCAN_ENV): the GDN prefix-slot scan with the conv over all rows,
    # the PLE over all rows, the attention's projections over all rows. Off until a 48-layer run passes with it
    # (SPEC_GDN_SCAN_ENV: the reason and the Galaxy status).
    spec_gdn_scan: bool = True
    # A speculative step's picks, drafts and MTP chain merged and fed on device (SPEC_DEVICE_FEEDBACK_ENV); takes effect
    # with device_token_feedback.
    spec_device_feedback: bool = True
    # The served speculative decoding's step-width policy (SPEC_POLICY_ENV): "" (every step at vLLM's k), "cost" or a
    # k-by-live-users spec. Read by the vLLM wrapper only when the server runs speculative decoding.
    spec_policy: str = ""
    # Gumbel-coupled sampled speculative steps (SPEC_GUMBEL_ENV, tt/gumbel_coupling.py): a sampled request's verify step
    # is the greedy step with shared noise (target = argmax(log p + G_t), draft = argmax(log q + G_t), G_t keyed by the
    # request and the absolute token index; greedy accept, device accept, deferred chain, one read) instead of Task
    # 146's host draws (three device round trips; 125.6 vs 91.3 ms per k = 3 step on the Galaxy, 2026-11-29). On by
    # default: the host tests prove the scheme exact (speculative tokens == the non-speculative coupled draws for every
    # k and drafter, chi-square vs the target distribution, absolute-index keying; tests/test_gumbel_coupling.py), and
    # the device ops are emulated op for op. Galaxy checks (not run yet): test_gumbel_spec_galaxy (spec == non-spec,
    # traced == eager, the device hash bitwise vs the host) and the 48-layer bench. Off: Task
    # 146's sampled verify (rejection sampling on the host), the fallback for requests the device draw does not serve
    # when the generator samples them.
    spec_gumbel: bool = True
    # The Gumbel-coupled sampled heads with 32 candidates per chip instead of 64 (SPEC_CANDIDATES_32_ENV): the device
    # draw keeps at most DEVICE_SAMPLING_MAX_TOP_K = 32 tokens, so no chip needs more than 32 candidates; when one chip
    # holds all 32 of a top_k = 32 request's kept tokens the coverage check (sampling.candidates_cover, any K) flags the
    # row and the host re-draws it from the full logits (exact; impossible below top_k = 32: the graded top_k is 20).
    # Halves the candidate program's per-row lists and the draw's sort (4 x 32 instead of 4 x 64 per row). On by
    # default (an optimization, the same distribution); off: 64, for comparing on the Galaxy
    # (tests/test_galaxy_sampled_head_cost.py times the program at both).
    spec_candidates_32: bool = True
    # The attention decode's KV write per head from the head-transposed k / v (KV_WRITE_TRANSPOSED_ENV).
    kv_write_transposed: bool = True
    # The MTP fuse's norms and fc projections on HiFi4 with fp32 accumulation (MTP_FUSE_HIFI4_ENV).
    mtp_fuse_hifi4: bool = True
    # A speculative step's picks / drafts read on a second command queue behind its accept and chain (SPEC_READ_CQ_ENV).
    spec_read_cq: bool = True
    # A verify step's n-gram embeddings in their own bf16 row (VERIFY_NGRAM_BF16_ENV).
    verify_ngram_bf16: bool = True
    # Row-replicated id reads as one read of the whole mesh tensor, each row from its column-0 chip on the host
    # (ROW_READ_MESH_ENV). The one-chip-per-row read (8f33d0a2dd, 2026-11-27) issues one blocking read per mesh row:
    # 8 x ~0.55-0.6 ms; the plain step's read_back went 1.74 -> 4.86 ms with it at an unchanged replay (66.3 ms, 48
    # layers, same bench), and the speculative step's id reads take the same path. On by default (an optimization, the
    # same values); off: the per-row reads, for the A/B on the Galaxy.
    row_read_mesh: bool = True
    # A traced plain step's id read on READ_CQ (PLAIN_READ_CQ_ENV). The step enqueues the next step's position inputs
    # (the write-ahead) on DECODE_CQ right behind its replay, then reads the ids on DECODE_CQ: the read waits for those
    # writes too. The 48-layer plain step's read_back is 4.3-4.7 ms against ~1.4 ms for the read alone (2026-11-29:
    # tests/test_galaxy_row_read_cost.py, 8 per-row reads). On READ_CQ, behind the replay's event, the read does not
    # wait for the writes and they overlap the host's token work. On by default (an optimization, the same ids); it
    # needs the second command queue (run_config.command_queues), else the step reads on DECODE_CQ as before.
    plain_read_cq: bool = True
    # A verify step's inputs in one per-chip row, one write per step (VERIFY_CHIP_ROWS_ENV).
    verify_chip_rows: bool = True
    # A verify pass's GDN recurrence inputs with one fp32 cast per layer (VERIFY_GDN_CAST_ONCE_ENV).
    verify_gdn_cast_once: bool = True
    # A verify pass's GDN body as one program (VERIFY_GDN_ROWS_SCAN_ENV).
    verify_gdn_rows_scan: bool = True
    # The PLE conv in decode and verify as a tap chain (PLE_TAP_CHAIN_ENV: why it is off).
    ple_tap_chain: bool = False
    # The QSA decode / verify block scores as two width-split matmuls (QSA_FAST_SCORES_ENV).
    qsa_fast_scores: bool = True
    # The YaRN correction range from this many times original_max_position_embeddings (MROPE_POSITIONS_FACTOR_ENV).
    mrope_positions_factor: int = DEFAULT_MROPE_POSITIONS_FACTOR

    @classmethod
    def from_env(cls, environ=None):
        gdn_decode_fused = env_flag(GDN_DECODE_FUSED_ENV, default=True, environ=environ)
        if gdn_decode_fused and gdn_state_bf16(environ):
            # The traced fused decode updates the fp32 state in place (its address is in the trace).
            raise ValueError(
                f"{GDN_STATE_BF16_ENV}=1 needs {GDN_DECODE_FUSED_ENV}=0: the fused GDN decode keeps fp32 state"
            )
        sparse_min_tokens = env_int(SPARSE_MIN_TOKENS_ENV, cls.sparse_min_tokens, environ)
        if sparse_min_tokens < SPARSE_TOKEN_MULTIPLE or sparse_min_tokens % SPARSE_TOKEN_MULTIPLE:
            raise ValueError(
                f"{SPARSE_MIN_TOKENS_ENV}={sparse_min_tokens}: must be a positive multiple of {SPARSE_TOKEN_MULTIPLE}"
            )
        fused_hc = env_flag(FUSED_HC_ENV, default=True, environ=environ)
        fused_boundary = env_flag(FUSED_BOUNDARY_ENV, environ=environ)
        if fused_boundary and not fused_hc:
            raise ValueError(
                f"{FUSED_BOUNDARY_ENV}=1 needs {FUSED_HC_ENV}=1: the boundary runs the fused hyper-connections"
            )
        return cls(
            gdn_decode_fused=gdn_decode_fused,
            gdn_conv_fused=env_flag(GDN_CONV_FUSED_ENV, default=True, environ=environ),
            gdn_norm_fused=env_flag(GDN_NORM_FUSED_ENV, default=True, environ=environ),
            gdn_dram_readers=gdn_dram_readers(environ),
            sparse_prefill=env_flag(SPARSE_PREFILL_ENV, default=True, environ=environ),
            sparse_min_tokens=sparse_min_tokens,
            batch_post_combine=env_flag(BATCH_POST_COMBINE_ENV, environ=environ),
            multicore_router=env_flag(MULTICORE_ROUTER_ENV, default=True, environ=environ),
            fused_shared_expert=env_flag(FUSED_SHARED_EXPERT_ENV, default=True, environ=environ),
            fused_hc=fused_hc,
            fused_hc_prefill=env_flag(FUSED_HC_PREFILL_ENV, default=True, environ=environ),
            hc_read_v2=env_flag(HC_READ_V2_ENV, default=True, environ=environ),
            moe_decode_l1=env_flag(MOE_DECODE_L1_ENV, default=True, environ=environ),
            moe_decode_glue=env_flag(MOE_DECODE_GLUE_ENV, default=True, environ=environ),
            fused_router_tail=env_flag(FUSED_ROUTER_TAIL_ENV, default=True, environ=environ),
            moe_expert_weights=expert_weights(environ),
            moe_fused_ksum=env_flag(MOE_FUSED_KSUM_ENV, default=True, environ=environ),
            moe_active_experts=env_flag(MOE_ACTIVE_EXPERTS_ENV, default=True, environ=environ),
            moe_ksum_rm_weights=env_flag(MOE_KSUM_RM_WEIGHTS_ENV, default=True, environ=environ),
            fused_projections=env_flag(FUSED_PROJ_ENV, default=True, environ=environ),
            ngram_preload=env_flag(NGRAM_PRELOAD_ENV, default=True, environ=environ),
            ngram_preload_wait_s=int(_environ(environ).get(NGRAM_PRELOAD_WAIT_ENV) or cls.ngram_preload_wait_s),
            ngram_lookup_ahead=env_flag(NGRAM_LOOKUP_AHEAD_ENV, environ=environ),
            fused_boundary=fused_boundary,
            async_tp_reduce=env_flag(ASYNC_TP_REDUCE_ENV, environ=environ),
            row_split=env_flag(ROW_SPLIT_ENV, default=True, environ=environ),
            slot_prefill_cache=env_flag(SLOT_PREFILL_CACHE_ENV, environ=environ),
            slot_prefill_cache_c32=env_flag(SLOT_PREFILL_CACHE_C32_ENV, environ=environ),
            slot_prefill_cache_c32_lengths=slot_prefill_c32_trace_lengths(environ),
            split_min_tokens=int(_environ(environ).get(SPLIT_MIN_TOKENS_ENV) or cls.split_min_tokens),
            split_keep_snapshots_s=float(
                _environ(environ).get(SPLIT_KEEP_SNAPSHOTS_S_ENV) or cls.split_keep_snapshots_s
            ),
            split_keep_max_extra_s=float(
                _environ(environ).get(SPLIT_KEEP_MAX_EXTRA_S_ENV) or cls.split_keep_max_extra_s
            ),
            split_keep_reuse=float(_environ(environ).get(SPLIT_KEEP_REUSE_ENV) or cls.split_keep_reuse),
            dram_census=env_flag(DRAM_CENSUS_ENV, environ=environ),
            serving_dram_headroom_mb=int(
                _environ(environ).get(SERVING_DRAM_HEADROOM_MB_ENV) or cls.serving_dram_headroom_mb
            ),
            sparse_fabric2d=env_flag(SPARSE_FABRIC2D_ENV, default=True, environ=environ),
            decode_matmul_configs=env_flag(DECODE_MATMUL_CONFIGS_ENV, default=True, environ=environ),
            fused_candidates=env_flag(FUSED_CANDIDATES_ENV, default=True, environ=environ),
            device_token_feedback=env_flag(DEVICE_TOKEN_FEEDBACK_ENV, default=True, environ=environ),
            device_sampling=env_flag(DEVICE_SAMPLING_ENV, environ=environ),
            spec_gdn_scan=env_flag(SPEC_GDN_SCAN_ENV, default=True, environ=environ),
            spec_device_feedback=env_flag(SPEC_DEVICE_FEEDBACK_ENV, default=True, environ=environ),
            spec_policy=served_spec_policy(environ),
            spec_gumbel=env_flag(SPEC_GUMBEL_ENV, default=True, environ=environ),
            spec_candidates_32=env_flag(SPEC_CANDIDATES_32_ENV, default=True, environ=environ),
            kv_write_transposed=env_flag(KV_WRITE_TRANSPOSED_ENV, default=True, environ=environ),
            mtp_fuse_hifi4=env_flag(MTP_FUSE_HIFI4_ENV, default=True, environ=environ),
            spec_read_cq=env_flag(SPEC_READ_CQ_ENV, default=True, environ=environ),
            verify_ngram_bf16=env_flag(VERIFY_NGRAM_BF16_ENV, default=True, environ=environ),
            row_read_mesh=env_flag(ROW_READ_MESH_ENV, default=True, environ=environ),
            plain_read_cq=env_flag(PLAIN_READ_CQ_ENV, default=True, environ=environ),
            verify_chip_rows=env_flag(VERIFY_CHIP_ROWS_ENV, default=True, environ=environ),
            verify_gdn_cast_once=env_flag(VERIFY_GDN_CAST_ONCE_ENV, default=True, environ=environ),
            verify_gdn_rows_scan=env_flag(VERIFY_GDN_ROWS_SCAN_ENV, default=True, environ=environ),
            ple_tap_chain=env_flag(PLE_TAP_CHAIN_ENV, environ=environ),
            qsa_fast_scores=env_flag(QSA_FAST_SCORES_ENV, default=True, environ=environ),
            mrope_positions_factor=mrope_positions_factor(environ),
        )

    def apply_to_args(self, args):
        """The decoder layer reads the GDN, MoE and hyper-connection switches from the ModelArgs (args.gdn_decode_fused
        into Qwen38GatedDeltaNet(decode_fused=...), the moe_* fields into MoEConfig.from_args, args.hc_fused and
        args.hc_fused_prefill into HyperConnection(fused=..., fused_prefill=...), args.hc_read_v2 into
        HyperConnection(read_v2=...), decode_matmul_configs into the MoE, QSA indexer, GDN and attention decode configs,
        args.boundary_fused into the layer's DecodeBoundary); the weight loaders and layers read args.fused_input_proj,
        the model args.fused_candidates. args.gdn_conv_fused into Qwen38GatedDeltaNet(conv_fused=...),
        args.gdn_norm_fused into Qwen38GatedDeltaNet(norm_fused=...),
        args.spec_gdn_scan into Qwen38GatedDeltaNet(prefix_scan=...),
        args.kv_write_transposed into Qwen38SlotAttention; args.mtp_fuse_hifi4 into the MTP head (tt/mtp.py
        fuse_compute_config); args.verify_gdn_cast_once and args.verify_gdn_rows_scan into the GDN verify scan;
        args.ple_tap_chain into the PLE layers (Qwen38PLE.tap_chain); args.qsa_fast_scores into the QSA indexer
        (IndexerConfig.from_args fast_scores)."""
        args.gdn_decode_fused = self.gdn_decode_fused
        args.gdn_conv_fused = self.gdn_conv_fused
        args.gdn_norm_fused = self.gdn_norm_fused
        args.fused_input_proj = self.fused_projections
        args.ngram_preload = self.ngram_preload
        args.ngram_preload_wait_s = self.ngram_preload_wait_s
        args.ngram_lookup_ahead = self.ngram_lookup_ahead
        args.gdn_dram_readers = self.gdn_dram_readers
        args.moe_sparse_prefill = self.sparse_prefill
        args.moe_sparse_min_tokens = self.sparse_min_tokens
        args.moe_batch_post_combine = self.batch_post_combine
        args.moe_multicore_router = self.multicore_router
        args.moe_fused_shared_expert = self.fused_shared_expert
        args.hc_fused = self.fused_hc
        args.hc_fused_prefill = self.fused_hc_prefill
        args.hc_read_v2 = self.hc_read_v2
        args.moe_decode_l1 = self.moe_decode_l1
        args.moe_decode_glue = self.moe_decode_glue
        args.moe_fused_router_tail = self.fused_router_tail
        args.moe_expert_weights = self.moe_expert_weights
        args.moe_fused_ksum = self.moe_fused_ksum
        args.moe_active_experts = self.moe_active_experts
        args.moe_ksum_rm_weights = self.moe_ksum_rm_weights
        args.boundary_fused = self.fused_boundary
        args.moe_sparse_fabric2d = self.sparse_fabric2d
        args.moe_decode_matmul_configs = self.decode_matmul_configs
        # The QSA indexer (IndexerConfig.from_args), the GDN and attention projections
        # (decoder_layer.projection_decode_configs).
        args.decode_matmul_configs = self.decode_matmul_configs
        args.fused_candidates = self.fused_candidates
        args.spec_gdn_scan = self.spec_gdn_scan
        args.kv_write_transposed = self.kv_write_transposed
        args.mtp_fuse_hifi4 = self.mtp_fuse_hifi4
        args.verify_gdn_cast_once = self.verify_gdn_cast_once
        args.verify_gdn_rows_scan = self.verify_gdn_rows_scan
        args.ple_tap_chain = self.ple_tap_chain
        args.qsa_fast_scores = self.qsa_fast_scores

    def as_dict(self):
        return asdict(self)


def command_queues(run_config=None, environ=None):
    """The command queues an entry point opens the mesh with: 2 when a traced speculative step reads its picks and
    drafts on a queue of its own (spec_read_cq, with the accept on device: SPEC_ACCEPT_ON_DEVICE_ENV), else 1."""
    run_config = RunConfig.from_env(environ) if run_config is None else run_config
    accept_on_device = _environ(environ).get(SPEC_ACCEPT_ON_DEVICE_ENV, "1") == "1"  # on by default (tt/model.py)
    return 2 if run_config.spec_read_cq and accept_on_device else 1


def check_async_tp_reduce(slot_users, enabled):
    """Whether the async TP all-reduce (tt/tp_async_reduce.py) is used. It runs only on a decode step of one token per
    mesh row, i.e. in the one-user-per-row layout; one user per chip puts a row's users side by side, so it would never
    run there: it is logged as not supported and left off (no persistent buffers for it)."""
    if slot_users and enabled:
        logger.warning(
            f"{ASYNC_TP_REDUCE_ENV}=1 is not supported with one user per chip (it needs one decode token per mesh row): "
            "the synchronous all-reduce runs"
        )
        return False
    return enabled


# The code revisions in the line: not switches, so a configuration difference leaves them out (perf/compare.py reports
# them apart, from each run's env.json).
REVISION_KEYS = ("vllm_tt_plugin", "tt_inference_server", "tt_metal")


@functools.lru_cache(maxsize=None)
def repo_commit(path):
    """Short commit of the git checkout that holds path, '+dirty' when it has uncommitted tracked changes; 'unknown'
    outside a checkout (e.g. an installed package in a container)."""
    if path is None:
        return "unknown"
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (commit + ("+dirty" if dirty else "")) if commit else "unknown"


def tt_metal_commit():
    """Short commit of the tt-metal checkout this code runs from."""
    return repo_commit(str(Path(__file__).resolve().parents[4]))


def _on_off(value):
    if value is None:
        return "n/a"
    if value == "mixed":
        return value
    return "on" if value else "off"


def _same(values):
    """The one value of a per-layer setting: None without layers, 'mixed' when the layers disagree."""
    values = set(values)
    if not values:
        return None
    return values.pop() if len(values) == 1 else "mixed"


def _state_dtype(gdn):
    """The dtype of a GDN layer's recurrent state as allocated: the users' state with one user per chip (_row_rec),
    else rec_state; 'fp32' / 'bf16'."""
    state = getattr(gdn, "_row_rec", None)
    if state is None:
        state = gdn.rec_state
    return {"FLOAT32": "fp32", "BFLOAT16": "bf16"}.get(str(state.dtype).split(".")[-1], str(state.dtype))


def _boundary_mode(layer):
    boundary = getattr(layer, "boundary", None)
    return "off" if boundary is None else boundary.mode


def _yarn_range(rope):
    correction_range = getattr(rope, "correction_range", None)
    return "n/a" if correction_range is None else "-".join(map(str, correction_range))


def active_config(model, traced, sample_on_device=False):
    """What the built model runs, read from its layers (so a test that changes a layer shows here too).
    traced: the decode replays captured traces. sample_on_device: tokens are selected on the device."""
    from models.demos.qwen38_flash_next.tt.moe import expert_weights_name
    from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, trace_region_bytes

    layers = model.layers
    gdn = [layer.attention for layer in layers if layer.is_linear]
    attn = [layer.attention for layer in layers if not layer.is_linear]
    moe = [layer.moe.cfg for layer in layers]
    ple = [layer.ple for layer in layers if layer.ple is not None]
    kv = [getattr(layer.attention, "kv_dtype", None) for layer in layers if not layer.is_linear]
    args = model.args
    config = {
        "traced_decode": _on_off(traced),
        # The entry point's own mode string (the vLLM wrapper: on / off / unsupported), else on / off.
        "sample_on_device": sample_on_device if isinstance(sample_on_device, str) else _on_off(sample_on_device),
        "layout": "slot" if model.slots is not None else "row",
        "slot_prefill_cache": "on" if getattr(model, "slot_prefill_cache_enabled", False) else "off",
        "slot_prefill_cache_c32": "on" if getattr(model, "slot_prefill_cache_c32", False) else "off",
        "slot_prefill_cache_c32_lengths": ",".join(
            map(str, getattr(model, "slot_prefill_cache_c32_lengths", SLOT_PREFILL_TRACE_LENGTHS))
        ),
        "sparse_prefill": _on_off(_same(c.sparse_prefill for c in moe)),
        "batch_post_combine": _on_off(_same(c.batch_post_combine for c in moe)),
        "sparse_fabric2d": _on_off(_same(c.sparse_fabric2d for c in moe)),
        "multicore_router": _on_off(_same(c.multicore_router for c in moe)),
        # The expert selection the built MoE layers run (moe.ROUTER_*), whatever the switch says.
        "router": _same(getattr(layer.moe, "router_path", "unknown") for layer in layers) or "n/a",
        "fused_shared_expert": _on_off(_same(c.fused_shared_expert for c in moe)),
        "fused_hc": _on_off(_same(hc.fused for layer in layers for hc in (layer.attn_hc, layer.mlp_hc))),
        "fused_hc_prefill": _on_off(
            _same(getattr(hc, "fused_prefill", False) for layer in layers for hc in (layer.attn_hc, layer.mlp_hc))
        ),
        # The merged read where the fused programs run (it falls back to the two programs where it does not take the
        # operands); n/a without them.
        "hc_read_v2": _on_off(
            _same(hc.read_v2 for layer in layers for hc in (layer.attn_hc, layer.mlp_hc) if hc.fused)
        ),
        "moe_decode_l1": _on_off(_same(c.decode_l1 for c in moe)),
        "moe_decode_glue": _on_off(_same(c.decode_glue for c in moe)),
        "fused_router_tail": _on_off(_same(getattr(c, "fused_router_tail", False) for c in moe)),
        # The routed experts' weight format the layers were built with (tt/moe.py EXPERT_WEIGHTS).
        "moe_expert_weights": _same(expert_weights_name(c) for c in moe) or "n/a",
        "moe_fused_ksum": _on_off(_same(getattr(c, "fused_ksum", False) for c in moe)),
        "moe_active_experts": _on_off(_same(getattr(c, "active_experts", False) for c in moe)),
        # Whether the fused k-sum reads the router tail's ROW_MAJOR weights (it needs the fused tail, k-sum and glue).
        "moe_ksum_rm_weights": _on_off(
            _same(
                all(getattr(c, f, False) for f in ("ksum_rm_weights", "fused_ksum", "fused_router_tail", "decode_glue"))
                for c in moe
            )
        ),
        # One input-projection matmul per GDN ([qkv | z | a | b]) and attention ([q | k | v | gate]) layer.
        "fused_projections": _on_off(
            _same(
                [bool(getattr(g, "_fuse_ab", False)) for g in gdn]
                + [bool(getattr(a, "_fused_qkv", False)) for a in attn]
            )
        ),
        # Whether a preload was started (its progress: model.ngram_preload, wait_for_ngram_preload), not whether it
        # is done: the line stays the same while it runs.
        "ngram_preload": _on_off(getattr(model, "ngram_preload", None) is not None),
        "ngram_lookup_ahead": _on_off(getattr(model, "ngram_lookup_ahead", False)),
        # The DecodeBoundary mode the layers run (staged / fused), off without one.
        "fused_boundary": _same(_boundary_mode(layer) for layer in layers) or "n/a",
        "decode_matmul_configs": _on_off(_same(c.decode_matmul_configs for c in moe)),
        # n/a with one user per chip: the async all-reduce needs one decode token per row (check_async_tp_reduce).
        "async_tp_reduce": "n/a" if model.slots is not None else _on_off(model.async_tp_reducer.enabled),
        "gdn_decode_fused": _on_off(_same(bool(g.decode_fused) for g in gdn)),
        # The decode conv as gdn_conv_decode + gdn_decode_qkv (QWEN38_GDN_CONV_FUSED); only with the fused decode.
        "gdn_conv_fused": _on_off(_same(bool(g.decode_fused and getattr(g, "conv_fused", False)) for g in gdn)),
        # The output norm and gate as gdn_rms_norm_gated (QWEN38_GDN_NORM_FUSED); only with the fused conv.
        "gdn_norm_fused": _on_off(_same(getattr(g, "_norm_w_rows", None) is not None for g in gdn)),
        # Readers per DRAM bank of the DRAM-sharded GDN input projection (QWEN38_GDN_DRAM_READERS), off: interleaved.
        "gdn_dram_readers": _same(
            getattr(args, "gdn_dram_readers", None) if getattr(g, "_dram_sharded", False) else "off" for g in gdn
        )
        or "n/a",
        "gdn_state": _same(_state_dtype(g) for g in gdn) or "n/a",
        "tiled_ple": _on_off(_same(bool(p.use_tiled_conv) for p in ple)),
        # The PLE conv as a tap chain (PLE_TAP_CHAIN_ENV), read from the built layers.
        "ple_tap_chain": _on_off(_same(bool(getattr(p, "tap_chain", False)) for p in ple)),
        # n/a in the row layout: the sampling candidates are a slot-decode output.
        "fused_candidates": _on_off(getattr(model, "fused_candidates", None)) if model.slots is not None else "n/a",
        # n/a in the row layout: only the slot decode (one user per chip) has the shared token-id input.
        "device_token_feedback": (
            _on_off(getattr(model, "device_token_feedback", None)) if model.slots is not None else "n/a"
        ),
        "device_sampling": _on_off(getattr(model, "device_sampling", None)) if model.slots is not None else "n/a",
        "spec_gumbel": _on_off(getattr(model, "spec_gumbel", None)) if model.slots is not None else "n/a",
        "spec_candidates": getattr(model, "spec_candidates", "n/a") if model.slots is not None else "n/a",
        "kv_cache": _same(str(d).split(".")[-1].lower() for d in kv if d is not None) or "n/a",
        # The region the mesh has (the server's comes from the serving spec), else the one the model expects.
        "trace_region_mb": (trace_region_bytes(model.mesh) if hasattr(model, "mesh") else TRACE_REGION_SIZE) >> 20,
        "prefill_chunk": model.prefill_chunk,
        "max_seq_len": args.max_seq_len,
        "layers": model.n_layers,
        "rope": f"{args.rope.rope_type}({getattr(args, 'rope_parameters_source', '?')})",
        # The YaRN correction range of the built RoPE (low-high, MROPE_POSITIONS_FACTOR_ENV), n/a for plain RoPE.
        "yarn_range": _yarn_range(args.rope),
    }
    mtp = getattr(model, "mtp", None)
    if mtp is not None:  # the draft head's fuse arithmetic (Task 143), read from the built head; only with a head
        # The verify step's input layout (chip / row / one: Qwen38FlashNextModel._verify_row_mode, TEN-150) and its
        # GDN input casts (TEN-151): speculative decoding needs the head.
        row_mode = getattr(model, "_verify_row_mode", None)
        config["verify_inputs"] = row_mode() if callable(row_mode) else "n/a"
        config["verify_gdn_cast_once"] = _on_off(bool(getattr(args, "verify_gdn_cast_once", False)))
        # The GDN verify body as one program (TEN-163), read from the built layers: switched on, with the prefix scan
        # and the fused projection it needs (Qwen38GatedDeltaNet.rows_scan_ready, less the per-pass slots).
        config["verify_gdn_rows_scan"] = _on_off(
            any(
                getattr(g, "rows_scan_switch", False)
                and getattr(g, "prefix_scan", False)
                and getattr(g, "_fuse_ab", False)
                for g in gdn
            )
        )
        config["mtp_fuse"] = "hifi4" if mtp.fuse_compute is not None else "default"
    config["tt_metal"] = tt_metal_commit()
    return config


def describe(config):
    """The active-configuration line: key=value in a fixed order."""
    return "Flash-Next config: " + " ".join(f"{k}={v}" for k, v in config.items())


def with_extra(config, extra):
    """config with an entry point's own settings (its row split, the server's revisions) appended before tt_metal."""
    if not extra:
        return config
    config = dict(config)
    commit = config.pop("tt_metal")
    config.update(extra, tt_metal=commit)
    return config


def log_active_config(model, traced, sample_on_device=False, extra=None):
    """Log the active-configuration line when it differs from the last one this model logged -> the config dict.
    extra: settings of the entry point itself, appended before tt_metal (with_extra)."""
    config = with_extra(active_config(model, traced, sample_on_device), extra)
    if getattr(model, "_logged_active_config", None) != config:
        model._logged_active_config = config
        logger.info(describe(config))
    return config
