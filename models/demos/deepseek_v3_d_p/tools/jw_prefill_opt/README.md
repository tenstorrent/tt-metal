# DeepSeek V4.1-Flash-1017 prefill: TTFT optimisations (handoff)

Author: Jerry Wang (jerrywang@tenstorrent.com), Nov 30 - Dec 7 2026. For: Saurabh Dawle.
Dec 7 update: a more accurate GPTQ store for the bfp4 encoder experts (section 3f), a drop-in replacement.

This work speeds up the ttnn prefill runner (one Blackhole Galaxy, 8 x 4 mesh, SP 8 x TP 4) with no measurable
accuracy loss. Every change sits behind an environment flag that is **off by default**, so your served runner behaves
exactly as before until you set a flag. Two exceptions: `JW_PRECREATE_WQB`, a correctness fix that is on, and the GPTQ
store, which BFP4 routed experts now use by default (section 3f; your default BFP8 experts are unaffected).

## 1. Summary

On your serving runtime (`V41PrefillRuntime`, your adopted 1M flags, 4K chunks), a 32K-token prompt goes from
3.03-3.16 s to **2.59-2.66 s (-15%)**. Accuracy is unchanged within measurement noise: next-token NLL within 0.005 of
the reference on prose, code and 32K text; MMLU 89.69 vs 90.13 for bfp8 (1-2 questions). One real bug is also fixed:
prompts that fit in a single chunk lost accuracy with the sparse chunk 0 (NLL 0.919 vs 0.688); now 0.684.

Where the speed comes from:

1. **All attention traced, including chunk 0** (`JW_A3_RATE1`, `JW_A3_REINDEX`, `PREFILL_V41_A3_CHUNK0` +
   `JW_C0_ALT_TRACE`). The runner was host-bound: the host spent about 445 ms issuing ops for a chunk that the device
   finished in about 180 ms. Tracing the remaining eager attention layers removes most of that host time.
2. **Device-time kernel work** (fused mHC, GPTQ-bfp4 experts, ND-sharded expert weights, partial RoPE, hybrid
   experts, and nine smaller items). Chip-0 device time per 4K chunk for the 20 encoder layers fell from 170.6 ms to
   121.7 ms (-29%); all 40 layers, 326.4 ms to 242.5 ms (-26%).
3. **Static-replica EPLB** (`JW_EPLB`). The busiest chip got 3.5 x the mean MoE load. One spare expert slot per chip
   holds a copy of a hot expert, which cuts a later 4K chunk from 0.335 s to 0.302 s.
4. **8K chunks** (`JW_CHUNK=8192`, `V41_MHC_L1=0`) help the standalone bench (-8% on a 32K prompt) but not your
   serving runtime, where the final chunk also runs the decoder: stay at 4K there (section 5).

## 2. Branches

Both branches are in tenstorrent/tt-metal. Each is your branch plus my commits on top.

| Your tree (guide v16 name) | Base | Handoff branch | What is in it |
|---|---|---|---|
| tree 1, `tt-metal-v41-main` (built) | `sdawle/dsv41_1017_percore_bottomup` `721bed84f9d` | `jerrywang/dsv41_1017_runtime_prefill_opt` | 5 commits: 4 small C++ op changes (rebuild needed) + `jw_mhc` generic_op kernel sources (JIT, no rebuild) |
| tree 2, `tt-metal-1017-serve` (runner source) | `sdawle/dsv41p_1017_tt-d-gen` `fddc0529841` | `jerrywang/dsv41p_1017_prefill_opt` | 5 commits: new kernel wrappers, model-code flags, benches + unit tests, offline tools, this README |

Tree 2's new Python modules find the kernel sources through `TT_METAL_HOME` (tree 1), as `ttnn.generic_op` does
for any kernel path.

Verified from a clean build (tt-galaxy-40, Dec 4): tree 1 at this branch's tip builds with `build_metal.sh`; the
recommended configuration run from both branch checkouts, with no workaround flags set, scores an 8K single-chunk
prompt at NLL 0.68449 (agreement 97.1%), identical to the tested tree; a 32K prompt in 8K chunks (standalone bench,
7 runs each, after warm-up) took 2.60-2.74 s from the branches vs 2.52-2.60 s from the tested tree on the same
machine (load average 24: the same within noise).

Runtime-branch C++ changes (tree 1):

| Commit | Change | Effect |
|---|---|---|
| dispatch reader | `noc_async_atomic_barrier()` before the kernel ends | fixes a race watcher flagged (semaphore increments not landed at exit) |
| masked_bincount | `JW_BC_CORES` grid (`auto` = 4-16 cores, ~128 rows per core) | 61.4 -> 19.7 us at 512 tokens per chip; bit-identical |
| moe_fused_swiglu | `SILU_CLAMPED` variant (same SFPU op and config as `unified_routed_expert_ffn`) | needed by the hybrid routed experts (`V41_HYBRID_T`) |
| post_combine_reduce | one barrier per token instead of one per expert row and weight | used by every measured run; ALSO carries an experimental column-group split (`JW_PCR_COLS=1`) that gives WRONG output; it is off by default, do not enable it |
| jw_mhc kernels | fused mHC mix / collapse, partial RoPE, EPLB remap, fp8 Engram dequant | see section 3 |

## 3. The optimisations, one by one

Device time = chip 0's kernel-duration sum for one 4K chunk (devprof), 20 encoder layers, production fabric
(`2d_torus_y` + `V41_MOE_ROW_RING=1`). Each row adds to the rows above it. "Bit-identical" means the layer outputs
match byte for byte; otherwise the accuracy check is named.

### 3a. Device-time kernel work

| # | Optimisation | Flag | Main files | Encoder device time | Accuracy |
|---|---|---|---|---|---|
| 0 | production baseline | - | - | 170.6 ms | - |
| 1 | fused mHC mix + collapse kernels (generic_op) | `V41_MHC_FUSED_MIX=1 V41_MHC_FUSED_COLLAPSE=1` | `jw_mhc_mix.py`, `jw_mhc_bf.py`, `jw_mhc_wsum.py`, `block.py` | 159.9 ms | PCC-checked (`test_jw_mhc_*`) |
| 2 | GPTQ-rounded bfp4 routed experts (encoder) | `V41_PREFILL_EXPERT_DTYPE=bfp4` (uses the GPTQ store by default, section 3f) | `moe.py`, `jw_gptq_store.py`, `tools/jw_prefill_opt/jw_gptq_run.py` | 149.5 ms | MMLU 90.13 = bfp8's 90.13 |
| 3 | tuned attention matmul program configs (on your serving runtime: 32K prompt 2.68 -> 2.64 s mean, -1.6%) | `JW_MM_TUNED=1` | `jw_mm_tuned.py` (installed by `prefill.py`), sweep in `test_jw_attn_mm_tune.py` | 144.0 ms | default fidelity (HiFi2) |
| 4 | native sliding-window SDPA | `V41_SWA_NATIVE=1` | `heavily_compressed_attention.py` | 142.6 ms | PCC-checked |
| 5 | ND-sharded routed-expert weights (the interleaved bfp4 stream was request-issue-bound) | `V41_EXPERT_ND_SHARDED=1` | `moe.py`, `tt_routed_expert.py` | 139.2 ms | bit-identical |
| 6 | bf16 mHC stack + async routed reduce-scatter | `V41_MHC_BF16_STACK=1 V41_MOE_RS_ASYNC=1` | `block.py`, `tt_reduce.py` | 137.6 ms | bit-identical |
| 7 | in-place partial RoPE on the 2 rope tiles (107 -> 25 us per call) | `V41_PARTIAL_ROPE=1` | `jw_prope.py`, `attention.py` | 133.8 ms | bit-identical; MMLU 89.91 vs 90.13 (1 question) |
| 8 | hybrid routed experts: experts with <= T tokens go to `moe_fused_swiglu` (needs the `SILU_CLAMPED` variant) | `V41_HYBRID_T=128` | `tt_routed_expert.py`, `moe.py` | 127.8 ms | NLL and agreement improve; MMLU 90.13 |
| 9 | bincount grid of 4-16 cores, not 64 | `JW_BC_CORES=auto` | C++ (tree 1) | 127.0 ms | bit-identical |
| 10 | torus on both axes (the TP axis wraps too) | `PREFILL_FABRIC_MODE=2d_torus_xy` | none (fabric config) | 124.5 ms | bit-identical |
| 11 | unpadded CSA compressor pooling | `V41_COMPRESS_FAST=1` | `attention.py` | 122.0 ms | more accurate: KL 0.0591 vs 0.0640 |
| 12 | Sinkhorn sum kept in DEST (mHC tail) | `V41_MHC_TAIL_CHAIN=1` | `mhc_fused_tail.py` | **121.7 ms (-29%)** | byte-identical |
| 13 | MoE TP-axis collectives as Ring | `V41_MOE_COL_RING=1` | `tt_moe.py`, `tt_reduce.py` | -2 ms | not bit-identical; NLL 0.68408 vs 0.68473, MMLU 89.47 (noise) |

All 40 layers: 326.4 ms -> 242.5 ms (-26%). MMLU of the full device config: 89.69 (bfp8 baseline 90.13; 0.44 points
= 1-2 questions out of the sample, within the standard error); its log-probability of the correct answer was the best
of every config measured.

### 3b. Host side: trace everything

| # | Optimisation | Flag | Main files | Effect | Accuracy |
|---|---|---|---|---|---|
| 14 | identity pre row allocated once (yours) + A3 + Engram island + A3 SWA | `V41_PREFILL_PRE_CACHED=1 PREFILL_V41_A3=1 V41_PREFILL_ENGRAM_ISLAND=1 PREFILL_V41_A3_SWA=1` | your flags | 4K chunk wall 0.50 -> 0.42-0.44 s | bit-identical to eager |
| 15 | A3 on decoder layer 20 (the ratio-1 source) and its consumers | `JW_A3_RATE1=1` | `attention.py`, `block.py` | 0.38-0.41 s | bit-identical at 1K chunks; at 4K only top-k tie-breaking differs; 16K-token NLL 0.6883 vs eager 0.6917 |
| 16 | A3 on the Reindex layers 24 / 28 / 32 / 36 (consumer A1 + a source-style A2 over layer 20's keys) | `JW_A3_REINDEX=1` | `attention.py` (`_rdx_*`), `block.py` | host issue 445 -> 292 ms; the chunk is now device-bound | bit-identical at 1K, NLL equal at 4K |
| 17 | sparse, traced chunk 0. Chunk 0 ran a dense masked SDPA (7.8 ms per consumer layer at 8K vs 0.64 ms sparse); the chunk-0 islands hung | `PREFILL_V41_A3_CHUNK0=1 JW_C0_ALT_TRACE=1` | `block.py`, `attention.py`, `csa.py`, `prefill.py` | 32K prompt in 8K chunks: chunk 0 1.05 -> 0.70 s | 16K prose NLL 0.68473 vs 0.684; code 0.579 vs 0.583 |

Why chunk 0 hung, and the fix: a CCL program first BUILT after the island captures gets its global semaphores (L1_SMALL)
where a captured island's transient buffers were. The next replay overwrites them, and the next call of that program
waits forever. Fix: the chunk-0 all-to-all programs use the other link count (their own program-cache entries) and are
built in `prefill.enable_islands` before any capture. `JW_C0_EAGER_A2=1` runs the chunk-0 A2 eagerly instead of
traced; same accuracy, same speed within noise.

### 3c. Expert load balance

| # | Optimisation | Flag | Main files | Effect | Accuracy |
|---|---|---|---|---|---|
| 18 | static-replica EPLB: the expert space becomes 32 x (12 + S) slots; spare slots hold exact copies of corpus-hot experts; a tiny remap kernel after the gate sends the odd token rows of a replicated expert to its copy | `JW_EPLB=1 JW_EPLB_SPARE=1 JW_EPLB_PLACE=eplb_place1_all.pt JW_EPLB_CACHE=<dir>` | `jw_eplb.py`, `moe.py`, `tt_moe.py`, `dm_jw_eplb_remap.cpp` | encoder device 127.9 -> 116.9 ms; later 4K chunk wall 0.335 -> 0.302 s (-10%) | replica bytes verified exact; NLL 0.682 vs 0.692 |

Placement: hot sets depend on the text domain (a prose-only placement covered 0% of code's hot experts), so the shipped
placement (`tools/jw_prefill_opt/eplb_place1_all.pt`, S = 1) is built from 5 domains (prose, MMLU, code / docs, chat,
GSM8K) with `eplb_build_place2.py` over `PREFILL_DUMP_ROUTING_DIR` dumps. S = 2 gave 0.300 s vs S = 1's 0.302 s.
`point_to_point` hangs on the 2D-torus fabric, so replicas are loaded at build time, not moved at run time.

### 3d. Chunk size

| # | Optimisation | Flag | Effect | Accuracy |
|---|---|---|---|---|
| 19 | 8K chunks | `JW_CHUNK=8192 V41_MHC_L1=0` (the 8K mHC does not fit the L1 layout) | 32K prompt -8% (later chunks -20% per token) | NLL-neutral |

16K chunks are faster only for prompts above about 24K tokens (later 16K chunk 0.22 s per 4K tokens), and chunk 0
costs more; 32K chunks run out of L1.

### 3e. Correctness fixes found on the way

| Fix | Flag | Symptom it fixes |
|---|---|---|
| precreate every indexer's full q_b weight before capture | `JW_PRECREATE_WQB` (**on by default**) | Built lazily, a Reindex layer's `_wq_b_all` was first used after the captures when the prompt is a single chunk; island replays overwrote it (layer-24 queries up to 3.4e38). An 8K single-chunk prompt with the sparse chunk 0 scored NLL 0.919 vs 0.688. Fixed: 0.684 (traced and eager chunk 0). Multi-chunk prompts are bit-identical with or without it. |
| precreate the chunk-0 all-to-all programs before capture | part of `JW_C0_*` | the chunk-0 hang above |
| bench: reset again after `enable_islands` | `JW_RESET_AFTER_CAPTURE=1` (bench) | the first island run read stale score masks |

The same "built after capture, then overwritten" failure mode (your DS4F-0262) caused both runtime bugs. Anything
created lazily on first use is exposed to it if its first use can come after the captures.

### 3f. Dec 7: a more accurate GPTQ store (drop-in replacement)

The Dec 4 store (`ttnn_bfp4_1017`) had two problems:

- Its gate/up Hessian applied the `ffn_norm` weight (gamma) twice, so GPTQ weighted the wrong input channels. Fixed in
  `jw_gptq_run.py` (the unfolded layout this runner uses takes the Hessian as is).
- It was calibrated on the CPU reference model's activations. The new store uses the chip's own MoE inputs: 20 eager
  4K-token prefill runs (59K tokens of prose plus 24K of MMLU text, none of it in the held-out text).

Same BFP4 grid, same `jw_gptq_store` format, same unfolded layout: `V41_PREFILL_GPTQ_STORE` loads it unchanged.

Held-out error (text neither fit saw), mean per-expert relative squared output error. New store: 19 of the 20 encoder
layers (all but 18), 1,367 experts. The Dec 4 store was scored on layers 0, 5, 10, 15 and 19 only.

| Projection | plain bfp4 rounding | Dec 4 store | new store |
|---|---|---|---|
| gate (w1) | 0.0083 | 44% less | 0.0021 (74% less) |
| up (w3) | 0.0098 | 45% less | 0.0025 (74% less) |
| down (w2) | 0.0111 | 39% less | 0.0019 (83% less) |

Per layer the new store removes 63-91% (gate/up) and 78-88% (down), and beats plain rounding on every expert scored.
For scale, bfp8 removes about 69%.

Generation, on the CPU reference model, teacher-forced on 2 held-out passages. Drift is the KL divergence of the
next-token distribution from the exact (MXFP4 checkpoint) model:

| Routed experts | mean drift | 99th-percentile drift | same top-1 token as exact |
|---|---|---|---|
| plain bfp4 rounding, all 40 layers | 0.068 | 0.85 | 94.6% |
| Dec 4 store on 0-19, new fit on 20-39 | 0.046 | 0.62 | 95.0% |
| new fit on all 40 layers | 0.042 | 0.57 | 95.05% |

**Not yet run on chip in this runner.** Before adopting it: build a fresh ttnn weight cache from it (point
`V41_WEIGHT_CACHE` at an empty directory; an existing GPTQ cache holds the Dec 4 codes), then check NLL and timing once
(section 10).

Where it is: Hugging Face, public repo [`jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts`](https://huggingface.co/jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts).
`layers_00-19/` (143 GB) is what this runner uses; `layers_20-39/` (143 GB) is the same fit for the decoder layers
(for a bfp4 decoder or the decode ring).

**It is the default.** Any build that converts BFP4 routed experts (`V41_PREFILL_EXPERT_DTYPE=bfp4`) takes the layers
the store holds (0-19) from it. The first such build downloads `layers_00-19/` (143 GB) into the Hugging Face cache
(`HF_HOME`); later builds find it there. Once the ttnn weight cache is complete, launches load the cache and never touch
the store. BFP8 layers (the default dtype, and `V41_PREFILL_EXPERT_BFP8_LAYERS`) always use the checkpoint: the
store's values sit on the BFP4 grid. A build that only converts layers the store does not hold (BFP4 decoder layers)
reads the repo's file list and downloads nothing.

`V41_PREFILL_GPTQ_STORE` overrides the default:

| Value | Store |
|---|---|
| unset or `hf` | `hf:jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts/layers_00-19` (`_JW_GPTQ_HF` in `tt/v41/moe.py`) |
| `hf:<org>/<repo>/<folder>` | another store on Hugging Face |
| `<dir>` | a local store, e.g. one you downloaded with `hf download jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts --include "layers_00-19/*" --local-dir <d>` then `<d>/layers_00-19` |
| `none` | off: plain BFP4 rounding of the checkpoint |

Rebuild (tools in this folder; CPU steps at `nice 19`):

1. Device dump: eager prefill (`JW_ISLANDS=0`) of the calibration sets with `PREFILL_DUMP_ROUTING_DIR=<dump dir>
   PREFILL_DUMP_MOE_X=1`, one `set*/` subdirectory per run.
2. Hessians: `dev_hess.py <dump dir> <hess dir> 0-39` (CPU, about 24 min for 20 layers).
3. Fit: `JW_HESS=<hess dir> JW_NOFOLD=1 jw_gptq_run.py quant <store dir> '{"default": "bfp4"}' 0-19` (CPU, 3 h 14 min
   for 20 layers as 4 workers x 12 threads; `JW_GPTQ_CHUNK` sets experts per batch).
4. Check: `decode_gptq_eval.py <held-out hess dir> <store dir> 0-19 4` for the held-out table, and
   `gen_check.py exact|rtn|gptq <out.pt> [store dir]` + `gen_compare.py exact.pt <others>` for the generation table.

## 4. Recommended configuration

On top of your adopted runner flags (stack_up.sh DECMG + LEVERS + row ring):

```bash
# fabric and MoE collectives
PREFILL_FABRIC_MODE=2d_torus_xy V41_MOE_ROW_RING=1 V41_MOE_COL_RING=1
# device kernels
V41_MHC_FUSED_MIX=1 V41_MHC_FUSED_COLLAPSE=1 V41_MHC_BF16_STACK=1 V41_MHC_TAIL_CHAIN=1 V41_SWA_NATIVE=1
V41_EXPERT_ND_SHARDED=1 V41_MOE_RS_ASYNC=1 V41_PARTIAL_ROPE=1 V41_HYBRID_T=128 JW_BC_CORES=auto V41_COMPRESS_FAST=1
JW_MM_TUNED=1   # tuned attention matmul configs (tt/v41/jw_mm_tuned.py, installed when prefill.py is imported)
# GPTQ-bfp4 encoder experts: BFP4 takes the Dec 7 GPTQ store from Hugging Face by default (section 3f); the ttnn weight
# cache is built from it on first launch, so use a fresh cache dir (an older GPTQ cache holds the Dec 4 codes)
V41_PREFILL_EXPERT_DTYPE=bfp4 V41_WEIGHT_CACHE=<fresh writable cache dir>
# every attention layer traced, including a sparse chunk 0
PREFILL_V41_A3=1 PREFILL_V41_A3_SWA=1 JW_A3_RATE1=1 JW_A3_REINDEX=1 PREFILL_V41_A3_CHUNK0=1 JW_C0_ALT_TRACE=1
# static-replica EPLB
JW_EPLB=1 JW_EPLB_SPARE=1 JW_EPLB_PLACE=<tools/jw_prefill_opt/eplb_place1_all.pt> JW_EPLB_CACHE=<writable dir>
# 8K chunks (JW_CHUNK=8192 V41_MHC_L1=0): no clear gain on the serving runtime; stay at 4K (section 5)
```

Keep OFF: `V41_ENGRAM_FP8UP` (prefill about 2 x slower on KMD 2.11.0), `JW_PCR_COLS` (wrong output),
`JW_SCORE_CLAMP` and the `JW_C0_SINGLE_MAXL` guard (both superseded by `JW_PRECREATE_WQB`).

Artifacts:
- GPTQ store (routed experts on the bfp4 grid, 143 GB): use the Dec 7 store (section 3f), on Hugging Face at
  [`jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts`](https://huggingface.co/jerrywangTT/DeepSeek-V4.1-Flash-1017-GPTQ-BFP4-experts) (`layers_00-19/`) and at `/mnt/nvme0/jerrywang/jwq/gptq/dec_dev0` on tt-galaxy-42. The Dec 4 store is still at
  `/mnt/nvme0/jerrywang/jwq/gptq/ttnn_bfp4_1017` on tt-galaxy-40 and tt-galaxy-42.
- The ttnn caches I used (also on .40 / .42 under `/mnt/nvme0/jerrywang/sd/`): `v41p_gptq/8x4` (encoder, GPTQ-bfp4),
  `v41p_local/8x4` (a local copy of your `v41p_1017_weight_cache/8x4`, decoder), `v41p_eplb1a` (EPLB slots).
- The offline tools still carry my paths: `jw_gptq_run.py` reads its Hessians and calibration text from
  `/mnt/nvme0/jerrywang/jwq/{hess,runs/data.pt}`, and `jw_gptq_run.py` / `nll_seg.py` import my CPU reference model
  (`model_cpu.py`, `dsv41_cpu.py`) from `/mnt/nvme0/jerrywang/cpuref` (copies on .40 and .42). The Dec 7 tools
  (`dev_hess.py`, `decode_gptq_eval.py`, `gen_check.py`) do the same, and `gen_check.py` reads its held-out text from
  `/mnt/nvme0/jerrywang/jwq/runs/data_decodetest.pt`. Edit the `sys.path` lines and `HESS` before running them elsewhere. The runner itself has no machine-specific paths.

## 5. Measured on your serving runtime

`tests/pcc/test_jw_rt_bench.py` drives `V41PrefillRuntime` the way your prefill runner does: `compile`,
`on_services_ready`, then one `prefill_chunk` per chunk with tt-d-gen's marked slot words (decoder and last-chunk flags
on the final chunk). Flags: your adopted 1M set (stack_up.sh `DECMG` + `LEVERS` + row ring, prefill_up.sh's
`PATH_A` / `A3` / `ISLANDS`), `max_seq_len` 1,048,576, one user. Prompt: 32,768 tokens (`ids32k.pt`), shifted by 7
tokens per run so prefix reuse never skips a chunk. Two timed runs after a warm-up run; tt-galaxy-40, Dec 4 2026.

| Configuration | Total (run 1 / run 2) | Chunk 0 | Middle chunks | Final chunk (+ decoder layers 20-39) |
|---|---|---|---|---|
| your flags, 4K chunks | 3.03 / 3.16 s | 0.39-0.42 s | 0.33-0.38 s | 0.54 s |
| + ours, 4K chunks | **2.59 / 2.66 s** | 0.31 s | 0.28-0.31 s | 0.51 s |
| + ours, 8K chunks | 2.47 / 2.62 s | 0.50-0.57 s | 0.46-0.73 s | 0.80-0.97 s |

**Stay at 4K chunks for serving.** 8K is within noise of 4K here: your runtime runs decoder layers 21-39 only on the
final chunk, and at 8K that chunk carries twice the decoder work. The gain is also smaller than on my standalone bench
(next section) because that bench runs all 40 layers on every chunk, where the decoder-side tracing (`JW_A3_RATE1`,
`JW_A3_REINDEX`) helps every chunk.

Not reproduced off your pod: the Engram row servers on hosts 31 / 29 (both arms read rows locally), `V41_PREFILL_WARM_ALL`
(both arms compiled positions on the warm-up run), `V41_PREFILL_HOST_IDS` (needs the runner's ids file; off in both
arms), and the KV Managers reading the export. This harness exports KV, not logits, so the accuracy numbers come from
the standalone bench.

## 6. Measured on the standalone bench (`test_jw_pf_bench.py`)

32K-token prompt (`ids32k.pt`), full 40 layers, traced, best of the timed runs:

| Setup | Total | Chunk 0 | Later chunk |
|---|---|---|---|
| your flags, 4K chunks (baseline; tt-galaxy-43) | ~4.1 s | | 0.51 s |
| + all device work + host flags, 4K chunks | 3.02 s | 0.69 s | ~0.34 s |
| + EPLB, 4K chunks | 2.98 s | 0.69 s | ~0.33 s |
| + 8K chunks | 2.61 s | 1.05 s | 0.52 s |
| + sparse chunk 0 (eager) | 2.36 s | 0.80 s | 0.51 s |
| + sparse chunk 0 traced (`JW_C0_ALT_TRACE`) | 2.27 s | 0.70 s | 0.51 s |
| + `V41_MOE_COL_RING` | 2.03-2.07 s (with the fp8 Engram upload, which is now off) | | |

Single-chunk 8K prompt, recommended config (tt-galaxy-40): 0.65-0.89 s (median 0.76 s) with the fix, vs 0.78-1.02 s
(median 0.83 s) with the old guard.

Accuracy (next-token NLL on held-out text, CPU-reference LM head, `tools/jw_prefill_opt/nll_seg.py`):

| Text | Reference | Recommended config |
|---|---|---|
| 16K prose, 8K chunks | 0.684 (4K chunks, path B) | 0.6847 (agree 97.4%) |
| 16K code | 0.583 | 0.579 |
| 32K prose, 16K chunks | 0.496 | 0.492 (agree 98.0%) |
| 8K single chunk | 0.688 (path B) | 0.684 (agree 97.1%) |
| warm-up run on a different text | - | bit-identical scores (no leakage from the warm-up) |

## 7. Tried and rejected

| Idea | Result |
|---|---|
| fp8 dispatch / combine (`V41_MOE_FP8_DISPATCH`, `_COMBINE`) | no gain |
| more dispatch workers, `V41_MOE_ROW_LINKS=4` | no gain; ROW_LINKS=4 hangs and left the chips unable to init |
| LoFi or bfp4 attention, bfp4 shared expert | attention is not fidelity-bound; accuracy cost |
| deeper routed-FFN weight CBs (3-4 slots) | corrupts the output (hidden 2-slot assumptions remain) |
| post_combine_reduce column groups (`JW_PCR_COLS=1`) | wrong output |
| fp8 Engram upload (`V41_ENGRAM_FP8UP`) | exact, but 2 x slower prefill on KMD 2.11.0 hosts |
| wider mHC matmul grids, unstable top-k sort | slower / changes outputs |
| indexer chunk q = 32, LoFi indexer | faster but selects worse |
| EPLB from one document's routing, applied to another | worse than none: hot sets are per text domain |
| 16K chunks for every prompt | slower below ~24K tokens |

## 8. Debug-only code you can delete

`JW_C0_{LOGDUMP, IDXCHK, IDXCHK_V, IDXDUMP, PROBE, PROBE_ALL, PROBE_ANY, PROBE_FRESH, PROBE_KV, HDUMP, YDUMP, TRACE,
OPSYNC, ZERO_IK, RDX_BUCKET, NANCHK, TEST, A2A, IDX, EAGER_TYPES, EAGER_MAXL, SINGLE_MAXL}`, `JW_SCORE_CLAMP`,
`JW_SPLIT_ROUTING`, `JW_SYNTH_ROUTING`, `JW_REMAP_ROUTING`, `JW_SPLIT_DEBUG`, `JW_RS_LOG`, `JW_OPLOG`,
`JW_TRACE_DEVPROF`, `JW_FP8UP_CHECK`, `V41_ENGRAM_CQ1`, `V41_ENGRAM_TP_SPLIT`, `JW_LINEAR_FIDELITY`. All default
off.

## 9. Open leads

- Where a 4K chunk's time goes now (device profile, all 40 layers, recommended config, mean over 32 chips): MoE 117 of
  228 ms; inside the MoE, dispatch 23.1 ms, combine 22.0, routed reduce-scatter 13.6, small-expert FFN
  (moe_fused_swiglu) 27.6, large-expert FFN 7.3, shared expert 12.3 (overlapped with dispatch), routing 16.6. On your
  serving runtime a 4K chunk takes ~0.29 s of wall time against ~0.12 s of chip-0 kernel time for its ~20 layers: most
  of the gap is chips waiting on each other at the cross-chip collectives.
- The one lever left with real upside: overlap MoE communication with expert compute (e.g. two token halves, the second
  half's dispatch under the first half's FFN, on separate sub-devices as the shared-expert overlap does). Estimated
  0-6% per chunk (only the ~18 ms of FFN per chunk can hide communication), possibly negative from doubled per-op
  overheads at 256 tokens per chip per half.
- Measured and dropped on your serving runtime (tt-galaxy-42, Dec 4): load-balance / reduce-scatter-skew fixes (ceiling
  from perfectly even routing: 116.9 -> 113.3 ms encoder device time per 4K chunk, <= 3%); split-K for the large-expert
  FFN (its kernel is 6% of MoE device time once V41_HYBRID_T=128 routes small experts to moe_fused_swiglu);
  V41_PREFILL_SUPER_ISLANDS=1 / 2 (2.62-2.68 s vs 2.58-2.67 s: the per-chunk gaps are chips waiting on each other, not
  host replay); V41_HYBRID_T=64 / 256 (no change vs 128).

## 10. Reproduce

```bash
# standalone bench (V41Prefill), 32K prompt in 8K chunks, recommended flags exported first
JW_N=32768 JW_CHUNK=8192 V41_MHC_L1=0 JW_LAYERS=40 JW_RUNS=3 JW_ISLANDS=1 JW_IDS_DEV=1 JW_IDS_PT=<ids .pt> \
  pytest models/demos/deepseek_v3_d_p/tests/pcc/test_jw_pf_bench.py -x -s
# your serving runtime (V41PrefillRuntime), as the prefill runner drives it
JW_N=32768 JW_CHUNK=4096 JW_MAXSEQ=1048576 JW_RUNS=3 JW_IDS_PT=<ids .pt> \
  pytest models/demos/deepseek_v3_d_p/tests/pcc/test_jw_rt_bench.py -x -s
# accuracy of a captured run (JW_OUT=<file> on the bench), against a reference capture
LO=64 K=2 JW_IDS_PT=<ids .pt> JW_CKPT=<checkpoint dir> python tools/jw_prefill_opt/nll_seg.py ref.pt run.pt
```
