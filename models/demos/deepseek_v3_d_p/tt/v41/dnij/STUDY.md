# Study: dnijemcevic/model_bringup's DeepSeek-V4.1-Flash prefill, and porting it under our ring

Written 2026-12-02 19:27 UTC. Read-only study: nothing was built, run on a device, or touched on a host.

## What was read

**Their side** (git object `FETCH_HEAD` in `/home/ttuser/sdawle/tt-metal-ssport`):

- Branch `dnijemcevic/model_bringup` at tip `865069aa97c` (2026-12-02, "CO.1 passed; converge model_bringup onto this
  branch"). It is the same branch as `model_bringup_batching`.
- Its main merge base is `d8954a394ca` (main of 2026-11-30). It carries 3,213 commits on top of that.
- Read with `git show FETCH_HEAD:<path>`. `/home/ttuser/sdawle/tt-metal-dnij` does not exist.

Path abbreviations for their tree:

| Short | Path |
|---|---|
| `MD` | `models/demos/deepseek_v41_flash_d_p` |
| `RES` | `MD/bringup/ledgers/galaxy_8x4-full/results` |
| `README` | the root `DEEPSEEK41_README.md` |
| `SET` | `MD/tt/settings.py` |
| `SC` | `MD/bringup/serving_contract.md` |
| `KID` | `MD/bringup/known_issues_detail.md` |

**Our side** (working tree of `/home/ttuser/sdawle/tt-metal-ssport`, HEAD `2eb1ce87d09`, base `fddc0529841`):

- `models/demos/deepseek_v3_d_p/tt/v41/*`
- the generic runner `models/demos/common/prefill/runners/prefill_runner.py`
- tt-d-gen `/home/ttuser/sdawle/tt-d-gen/tt-d-gen-delta` (HEAD `e8ff7582`)
- the deployed config `/mnt/tt-data/sdawle/pod_v41/serving/stacks/v41ax_1m_lastdec_L/prefill.json`
- the ring contract `/home/ttuser/sdawle/tt-blaze-1017-serve/blaze/models/deepseek_v4_1_flash_4_GLX/kv_migration.py`
- the postmortem `/home/ttuser/sdawle/tt-blaze-1017-serve/docs/deepseek_v4_1_flash/postmortem.md`

**Evidence labels:**

- **VERIFIED:** read in code, or in a ledger / json holding a measured number.
- **INFERRED:** reasoned from the above, not measured.
- Two read-only sub-studies checked the tt-d-gen compatibility (section 3) and their accuracy evidence (section 4). Their
  citations were spot-checked: the deployed `prefill.json` and tt-d-gen `pipeline_types.hpp:52-80` were re-read directly.

---

## 0. Answer in one screen

- **Architecture.**
  - Mesh 8x4: SP 8 over mesh rows, TP 4 over columns, at the engine and cache interface (`MD/tt/runners/adapter.py:6-7`).
  - The compute is effectively **SP = 32 by rows**: every chip runs attention, mHC and the residual on its own
    S / 32 rows, with whole hidden rows and replicated attention weights (`SET:1164-1203`, `MD/tt/model.py:22-38`).
  - Chunk 5,120 by default (160 rows a chip). 8,192 is experimental.
  - **Fully eager, no Metal trace.**
  - It depends on about 1,650 files of C++ and forked ops that exist only on their branch: `ttnn.bringup.*`, plus
    native ops under `ttnn/cpp/ttnn/operations/{layer_send,chunk_program,...}`. It also depends on main of 11-30, while
    ours is main of 10-15. **It can only run on its own tt-metal build.**
- **Performance.** All in DECODER_SKIP=decode mode: layers 0-19 plus layer 20's KV head only, so the decoder layers
  21-39 never run.

  | Measure (5,120 chunk) | 51,200 history | 524,288 history | 1,024,000 history |
  |---|---|---|---|
  | Steady wall (VERIFIED, CV.1) | 65.2 ms | 71.1 ms | 77.5 ms |
  | Serving wall, per-layer D2H acks (VERIFIED) | 68.6 ms | 71.4 ms | 79.7 ms |
  | Device (VERIFIED) | 57.1 ms | 64.1 ms | 71.8 ms |

  - Steady throughput is 78.5k new tok/s at 51,200 history.
  - Per token that is about **5-7x faster than our encoder chunk**: their ~13 us per token vs our ~75-95 us per token.
  - A full 40-layer chunk was last measured at **165.2 ms wall / 148.1 ms device** (P.67, 2026-11-18, 51,200 history).
  - **No cold full-prompt time at 131k or 1M was found in their ledger.**

  Estimates for our workloads (INFERRED, assumptions in 2.4):

  | Workload | Theirs, ported | Ours |
  |---|---|---|
  | Cold 131k | ~1.9-2.1 s | 9.7-12.2 s |
  | Cold 1M | ~16-17 s | 110.5 s |
  | Returning turn of ~1.5k on 130k, prefix reuse ported | ~0.15-0.5 s | ~1.27 s runner time |
  | Returning turn, no prefix reuse | ~1.9-2.1 s (worse than ours) | ~1.27 s runner time |

- **Serving.** Not compatible with our tt-d-gen plus ring unchanged. What breaks:
  - their 5-config, token-addressed served contract: fp8 192-byte index rows and a `Snapshot` window config, which our
    KV Manager does not support;
  - the slot-word flag bits;
  - the host-sink API;
  - empty chunks;
  - `KV_BLOCK_SIZE` 64 vs our 128.

  Their own serving integration targets a different tt-d-gen branch (`jazpur/dsv4-disag`, queued task DG.1).

- **Accuracy.**
  - Gated on their own fp32 CPU reference at rung `last` (51,200-token golden prefix plus one device chunk, 40 layers):
    `err_final_hidden` 0.1334 against a limit of 0.2422; top-5 overlap 1.0.
  - The goldens and the weights are `deepseek-ai/DeepSeek-V4.1-Flash` rev `5254448…`, **not the 1017 checkpoint our ring
    serves**.
  - Never run against a real decode.
  - Routed experts are bfp4_mse; the prefill's own history is bfp4; the TP partial sums are bf16.
- **Port.** The cheapest working port:
  - their model and runtime on their tt-metal build;
  - OUR runner, OUR KV export and table (`tt/v41/kv_export.py`), and OUR tt-d-gen config with chunk 5,120;
  - a shim runtime: slot word → (slot, `last` = bit 28); our sink; empty chunks ack-only; `KV_BLOCK_SIZE`=128;
  - one export tap in their `TtCompressor.write`, plus a per-layer copy of their 128-row window snapshot;
  - their `DECODER_SKIP=exact` driven by tt-d-gen's `pd_decoder_cone` bit 28, with `off` as the fallback.

  About **5-7 engineer-days to a first AgentX number**, and **+3-5 days for prefix reuse**, without which returning
  turns regress.

---

## 1. Architecture

### 1.1 Mesh, SP / TP, token placement (VERIFIED)

| Item | Their model | Where |
|---|---|---|
| Mesh | Blackhole Galaxy 8x4, 32 x p150b, `FABRIC_2D_TORUS_XY` | README:24-27; `MD/tt/runners/adapter.py:6-7` |
| Engine-facing SP x TP | SP = 8 mesh rows (axis 0) x TP = 4 columns (axis 1); engine input uint32 `[SP, 1, chunk/SP]`, sharded on axis 0, replicated on axis 1 | `adapter.py:24-28, 246-259`; SC:15-18 |
| Model rows | Natural blocks: mesh row r holds positions `[start + r S/SP, start + (r+1) S/SP)`. The engine's `ring_sdpa_reshuffle` order is un-shuffled on the host with `WindowGeometry.server_rows`; this is the identity when `start % chunk == 0` | `MD/tt/model.py:22`; `adapter.py:246-259` |
| **"SP = 32"** | **Effectively yes for compute.** ATTN_SP32_PROJ / ATTN_SP32 / OWN_ROWS (all default `on`): chip (r, c) owns rows `[(r TP + c) S/32, ...)`, 160 rows at 5,120, with the whole hidden. The residual, mHC streams, norms, q_a / kv, RoPE, attention and the MoE residual "owners" all live there. Dense attention weights are replicated: wq_b / wo_a / wo_b, +~80 MiB a layer a chip | `SET:1164-1203`; `MD/tt/model.py:24-38` |
| What TP still does | Embedding `[S/SP, H/TP]`, then one all_to_all a chunk. Engram projection columns. Served-cache placement: TP-dedup stripes for window / compressed KV, TP-replicated index keys | `MD/tt/model.py:38`; `MD/tt/runners/kv_contract.py:24-28` |
| Chunk | Default 5,120 (160 rows a chip; tuned configs MM_TUNED160). Experimental 8,192 (MM_TUNED256; single 8,192 = 91.7k tok/s at 51,200). The chunk must be a multiple of 1,024 (DS41-297) | README:44-47, 441-450; `SET:44,55`; `RES/../HANDOFF_20261119.md` section 5 |
| Max seq | Deploy 1,044,480 = 204 x 5,120. The runtime asserts `max_seq % chunk == 0` | `adapter.py:181`; README:40 |

### 1.2 How each block runs (VERIFIED unless marked)

**Attention**

- SP32 per chip:
  - fused `[wq_a | wkv]` matmul, then the window KV;
  - the window region is a 128-row carry plus the chunk;
  - a sparse SDPA over `[window | top-k 512 of the KV source's compressed history]`.
- Op: fork `ttnn.bringup.sparse_sdpa` (`MD/tt/sparse_attention.py`, `tt/attention.py`).
- History each chunk: with `STATIC_TABLES=off` (default, `SET:240`), each chunk gathers the slot's SERVED rows over the
  mesh.
  - The rows are packed to bfp4 records first (`HISTORY_FORMAT=bfp4`, `SET:374`, `ttnn.bringup.ckv_bfp4_rows`).
  - The gathers are hidden behind compute by a "gather engine" on sub-devices: `SINGLE_GATHER_ENGINE=on` (`SET:1747`)
    and `HISTORY_GATHER_HIDE=on` (`SET:276`).
- Window state:
  - Private per slot: a 192-row ring (`WINDOW_KV_KEEP=snapshot128`, `SET:1321`).
  - Served per layer: a 128-row snapshot at decode's cap.

**Compressor** (layers 2, 8, 14 at ratio 2; layer 20 at ratio 1)

- `[wkv | wgate]` replicated, then pair-softmax pooling (fork `pair_pool`), norm, and RoPE.
- Outputs: bf16 `ckv` and a RoPE'd bf16 index key `k` (`MD/tt/compressor.py:1220-1234`).
- `write` (`compressor.py:1283-1330`) all-gathers the chunk's rows to every chip (`_gathered`, `:1236`) before the
  served write.

**Indexer**

- Ring score over axis 0: fork `ring_indexer_score_dsa`, with `natural_query_blocks`.
- `topk_large_indices` 512.
- Exact block-max pre-selection above 262,144 keys (`INDEXER_BLOCK_SELECT=on`, `SET:1081`; README:63-64).
- The index source scores a private bfp8 copy of the keys (`INDEX_K_COPY=bfp8`, `SET:1028`).
- Layer 20 additionally builds a 2,048-block candidate pool.
- The re-index layers 24 / 28 / 32 / 36 score within that pool (`TtCandidateIndexer` / `TtReindexer`; repo_map rows
  40-41).

**MoE**

- Marko Staletovic's MoE block on fork `ttnn.bringup.moe_block`, the only path since CL.1 (`MD/tt/moe_block_v2_adapter.py:1-37`).
- Pipeline: fused head (x gather, shared expert, router, routing exchange and planner), then sparse 2D dispatch, then
  routed experts plus combine in one program, then the tail.
- Experts are parallel over all 32 chips (INFERRED from the 2D dispatch).
- Routed weights are `bfp4_mse` (`SET:426`). The shared expert runs at LoFi.
- The fabric payload is 6,208 B (split rows).

**mHC** (4 streams)

- A fused chain: forks `mhc_pre_xing` / `mhc_post`, Sinkhorn in fp32 on the SFPU (`HC_SINKHORN=sfpu_fp32`,
  `MHC_FUSED=on`, `SET:599`).

**Engram** (layers 1, 14)

- Host-side: C++ hash plus lookup (`MD/tt/csrc/engram_host.cpp`; `ENGRAM_HOST_IMPL=cpp`, `SET:350`), run async
  (`ENGRAM_ASYNC=on`, `SET:888`).
- Tables are resident in host RAM (`ENGRAM_TABLE=resident`, `SET:841`; ~190-210 GB host RAM, README:162).
- The device path exists but is off (`ENGRAM_DEVICE=off`, `SET:915`: 6.6 GB a chip).
- One ids read-back a chunk feeds the hash (`adapter.py:303-304`, ~1.5 ms).

**Decoder modes** (`DECODER_SKIP`, `SET:1292`; default `off`, every perf number uses `decode`)

| Mode | What runs |
|---|---|
| `off` | All 40 layers on every chunk |
| `decode` | Layers 0-19 plus layer 20's `kv_only` head; 21-39 never run. Decode is expected to run `[P, N)` through all 40 layers with "Decoder SWA Bounded Replay", which is approximate. Layers 20-39's window snapshots are not written (SC:145-189) |
| `exact` | The decoder is skipped on chunks passed `last=False`. A chunk passed `last=True` runs all 40 layers; its decoder carry is masked to start class 0, so each decoder layer 20+k is exact from start + (k+1) x 127 (KID P.30; `MD/tt/model.py:1508-1716`) |
| `replay128` | A 1,024-row decoder tail model on the last 128 rows. Approximate |

**Traced vs eager**

- No `begin_trace_capture` / `execute_trace` anywhere in `MD/tt` (grep).
- The MoE-half trace (P.61) was removed by FIX.33 (repo_map row 88).
- SC:382 says `PREFILL_USE_TRACE=0`.
- The host is kept off the critical path in other ways:
  - `POS_DYNAMIC=on` (`SET:1933`): every per-chunk value is a runtime arg, so there are 0 program builds after warm-up
    (`tests/test_no_rebuild.py`);
  - native C++ `chunk_program` / `layer_send` ops with runtime-arg slots;
  - `HOST_HIDE`, `LEAN_PY`.
- The host is still near-critical: at 524k, enqueue takes 54-56 ms of a 71 ms wall (`RES/CV.1_report.md:134`).

### 1.3 C++ / custom ops not in our base (VERIFIED by `git diff --stat`)

**Size of the gap**

- `git diff fddc0529841 FETCH_HEAD --stat -- ttnn tt_metal`: **9,371 files, +957,711 / -202,629**.
  - Most of that is main drift: our base sits on main of 10-15 (`20778bdbcda`); theirs on main of 11-30 (`d8954a394ca`).
- Their own delta over main of 11-30 (`git diff d8954a394ca FETCH_HEAD -- ttnn tt_metal`): **1,653 files, +313,787 / -425**.

**`ttnn/ttnn/bringup/` forks** (`ttnn.bringup.*`, index in `ttnn/ttnn/bringup/INDEX.md`, built into
`bringup_nanobind.cpp`). Files changed per fork:

| Files | Forks |
|---|---|
| 100+ | `moe_block_ttnn` (192), `sdpa` (137, sparse_sdpa), `flat_routed_expert_ttnn` (123) |
| 30-99 | `mhc_pre_ttnn` (72), `mhc_post_ttnn` (69), `rms_norm_ttnn` (61), `moe_ag` (47), `indexer_score` (44), `embedding` (31), `topk_large_indices` (30) |
| 20-29 | `layer_send_ttnn` / `chunk_program_ttnn` (28 each), `unified_routed_expert_ffn` (26), `rotary_embedding_indexed` / `combine` (25 each), `dispatch` (24), `high_bw_all_gather_ttnn` (22), `update_padded_kv_cache` / `prepare_chunk_recurrence` / `fabric_reduce_scatter_ttnn` (21 each), `offset_cumsum` / `gather_engine_ttnn` (20 each) |
| under 20 | `ckv_bfp4_ttnn` (18), `grouped_matmul_ttnn` (11), `fp8_rows_ttnn` (8), `pair_pool_ttnn` / `block_select_ttnn` (7 each) |

The model calls about 35 distinct `ttnn.bringup.*` entry points, for example: `ckv_bfp4` 33 call sites, `mhc_post` 15,
`rms_norm` 13, `ring_indexer_score_dsa` 13, `sparse_sdpa` 11, `moe_block` 8, `gather_engine` 8.

**New C++ ops** under `ttnn/cpp/ttnn/operations/`: `layer_send`, `chunk_program`, `fabric_reduce_scatter`,
`grouped_matmul`, `ckv_bfp4_rows`, `pair_pool`, `unpack_fp8_rows`, `pack_fp8_rows`, `block_max_bf16`, `block_keys`,
`block_gather`.

**tt_metal core changes:**

- `tt_metal/api/tt-metalium/workload/{program,mesh_workload}.hpp`, `impl/program/program.cpp`: program hash / args table.
- `impl/allocator/*`.
- Blackhole `llk_pack_untilize` (+425 lines).
- The jit_server cache pruner.
- dispatch `data_collector`.
- The experimental `deepseek_prefill/moe_grouped_topk` and `rotary_embedding_indexed`, plus 8 CCL writer-kernel edits.

**Upstream ops their model uses that our main-of-10-15 base predates** (INFERRED from the fork INDEX "retired" notes):
`ttnn.experimental.high_bw_all_gather` (#61387), the RoPE chip table (#64703), MoE down-bank layout (#67450), fp32
`moe_grouped_topk` (#60550).

**Conclusion (VERIFIED):** the model code depends on C++ that exists only on their branch. Our tt-metal build cannot run
it. The port runs their tree as its own build (section 5c).

---

## 2. Measured performance

### 2.1 The single-request 5,120 ladder (VERIFIED: `RES/CV.1_report.md:67-112`, README:79-104, `RES/CV.1.json`)

**Conditions every number below assumes:**

- `BRINGUP_CHUNK=5120 DS41_DECODER_SKIP=decode DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc`.
- Layers 0-20 run: 0-19 full, 20 = KV head only.
- One chunk at a given history, each preceded by the real previous chunk.
- Wall = median of 10 clean warm runs, program-cache misses refused.
- Device = slowest chip, one real-time-profiled run.
- "Serving" = the same chunk through `adapter.prefill_chunk` with tt-d-gen-style per-layer D2H acks.
- "Resumed" = the first chunk after a prefix hit (128 encoder-replay rows, `global_write_start`).
- new tok/s = 5,120 / wall.

| History | 51,200 | 131,072 | 139,264 | 262,144 | 524,288 | 786,432 | 1,024,000 |
|---|---|---|---|---|---|---|---|
| steady wall ms | 65.2 | 67.1 | 68.1 | 68.6 | 71.1 | 78.3 | 77.5 |
| steady device ms | 57.1 | 59.2 | 59.6 | 61.0 | 64.1 | 70.7 | 71.8 |
| resumed wall ms | 67.0 | 68.5 | 70.1 | 71.2 | 72.8 | 78.4 | 80.0 |
| serving wall ms | 68.6 | 69.6 | 69.8 | 70.4 | 71.4 | 79.9 | 79.7 |
| steady new tok/s | 78.5k | 76.3k | 75.2k | 74.6k | 72.0k | 65.4k | 66.1k |

Further facts (all VERIFIED):

- The caller's quoted CV.1 claim holds (`CV.1_report.md:80`): 57.57 ms device / 65.7 ms wall at 51,200.
- At 524k: serving wall median 71.2 ms, p90 74.2, over 60 runs (`:131`).
- Outliers are host stalls on about 8 % of runs, +6..24 ms (DS41-457).
- Device ms by section at 139,264 (README:102): experts 28.2, attention 18.8, ffn_residual 4.1, attn_residual 3.7,
  indexer 1.8.
- A normal 524k run spends 54-56 ms enqueueing and 15-17 ms in the device tail (`CV.1_report.md:134`).
- Determinism: max abs diff 0.0.

**Single 8,192 and packed** (VERIFIED, README:441-455; layers 0-20, decode mode):

| Case | 51,200 | 1,024,000 |
|---|---|---|
| single 8,192 | 91.7k tok/s | 72.8k tok/s |
| 4 x 2,048 packed | 82.0k tok/s | 66.5k tok/s |

Packed chunks need tt-d-gen segment support that does not exist.

### 2.2 What the ladder does NOT measure

**The decoder half (layers 20-39).** Their full 40-layer chunk measurements:

| Date / tree | Measurement | 40 layers | Layers 0-20 only |
|---|---|---|---|
| 2026-11-18 (P.67) | framework profile, rung `last`, 5,120 chunk at 51,200, `covered_layers 40` | **165.2 ms wall / 148.14 ms device** (`RES/P.67.json`: `chunk_wall_ms`, `device_ms_total`) | 74.1 / 60.7 ms the next day (`RES/agentx_ladder_20261119.md:12`) |
| 2026-11-03 (P.30) | `test_decoder_skip_time` at 51,200 | 194.5 / 167.9 ms wall / device | 108.3 / 83.6 ms (KID:920-925) |
| 2026-11-03 (P.30) | same, at 512,000 | 229.8 / 206.0 ms wall / device | 112.7 / 91.8 ms (KID:920-925) |

- On these trees the full chunk cost **1.8-2.4x** the decode-mode chunk.
- The decoder half grows faster with history than the encoder half. The likely cause is layer 20's ratio-1 history
  gather and the 4 re-index indexers (INFERRED).

**A cold full prompt.**

- No 131k or 1M end-to-end prefill time was found: a grep for TTFT / full-prompt / cold timings across `RES`, the
  handoffs, supervision and `known_issues` found nothing.
- `prefill_seconds` / `chunk_seconds_c10` are golden-ladder harness times, not serving times (BREADCRUMBS.0003:812).

**Short turn** (VERIFIED, KID:991-1003, 2026-11-03 tree): 512 new tokens on a cached 51,200 prefix.

| Mode | Wall / device |
|---|---|
| `exact` | 224.1 / 178.3 ms |
| `replay128` | 216.4 / 142.6 ms |

Host-bound (DS41-205).

### 2.3 Our numbers used for the comparison (VERIFIED, our postmortem)

| Measure | Value | Source |
|---|---|---|
| Cold 131k | 9.7-12.2 s | DS41F-0180, `postmortem.md:25701` |
| Cold 1M | 110.5 s | same |
| Encoder chunk (tree A) | 0.41-0.44 s per 4,096-token chunk at 0-131k | `postmortem.md:23005, 23156` |
| Cold 131k, averaged | ~0.30-0.38 s a chunk | INFERRED: 9.7-12.2 s / 32 chunks |
| Decoder-layer chunk | 0.69-0.79 s | `postmortem.md:23131` |
| Returning turn, 1-2k new (2P C20) | runner busy 1.27 s p50 = restore 0.38 + encoder 0.15 + last-chunk decoder 0.54 | `/home/ttuser/sdawle/v41ax_logs/ttft_study_ours_20261201.md:13-16` |
| Returning turn (1P val2b) | 1.45 s | same |

- **Per token:** ours ~73-107 us; theirs ~13 us (5,120 tokens / 65-70 ms).
- Their encoder is about **5-7x faster** per token at equal context (INFERRED from the two measured sets).

### 2.4 Apples-to-apples estimates (INFERRED)

Assumptions:

- **A1.** Chunk walls follow the CV.1 serving column, linearly interpolated. Below 51,200 history, 66 ms; there is no
  rung there.
- **A2.** One 40-layer decoder chunk per request: `exact` mode with tt-d-gen's bit 28, policy L. It costs 145-165 ms at
  ≤ 131k and 200-250 ms near 1M.
  - Basis: P.67's 165.2 ms on the 11-18 tree; the encoder half has since dropped 74.1 → 65.2 ms; the decoder grows with
    history (+35 ms from 51k to 512k on the P.30 tree).
- **A3.** Our export writes plus one sync a chunk add 3-8 ms a chunk. Unmeasured.
- **A4.** Prefill "run" time only. Queue, KV transfer and ring replay are excluded; they are the same machinery on both
  sides.
- **A5.** The 1017 weights do not change the speed.
- **A6.** Chunk 5,120. Our tt-d-gen migrates `S' = floor128(S - 1)` under the decoder cone.

| Workload | Their prefill, ported (estimate) | Ours (measured) | Ratio |
|---|---|---|---|
| Cold 131k (S' = 130,944 = 25 chunks + 2,944) | 10 x 66 + 15 x 69.1 + 1 decoder chunk 145-165 + export 0.08-0.21 s = **~1.9-2.1 s** | 9.7-12.2 s | ~5-6x |
| Cold 131k, `DECODER_SKIP=off` (all 40 layers every chunk) | 26 x 150-165 ms = **~3.9-4.3 s** | 9.7-12.2 s | ~2.5-3x |
| Cold ~1.04M (204 chunks) | encoder sum 15.05 s (10 x 66, 16 x 69.1, 26 x 70.0, 51 x 70.9, 51 x 75.7, 50 x 79.8) + decoder 0.2-0.25 + export 0.6-1.6 = **~16-17 s** | 110.5 s | ~6.5-7x |
| Returning 1.5k on 130k, as deployed today (tt-d-gen resends from 0; no runner-side reuse in their code) | full recompute = **~1.9-2.1 s** | 1.27 s (2P) / 1.45 s (1P) | **0.6-0.75x (a regression)** |
| Returning 1.5k on 130k, prefix device-resident (H1-style skip / resume at the last chunk boundary) | one 40-layer chunk, **~0.15-0.17 s** | 1.27-1.45 s | ~8x |
| Returning 1.5k on 130k, prefix restored from a host store (H2-style) | ~0.15 s + restore ~0.2-0.4 s = **~0.35-0.55 s** | 1.27-1.45 s | ~3x |

**AgentX C20** (INFERRED):

- Prefill run time is 14-18 % of summed TTFT and the queue is 9-23 %. Ring work is 62-77 % (DS41F-0180,
  `postmortem.md:25709-25710`).
- With reuse ported, run and queue shrink several-fold. That could cut P50 noticeably: the baseline 4.66 s → perhaps
  ~3.5-4 s.
- P90 / P99 (12.62 / 21.66 s) are dominated by holder-copy ring replay, so they would move little, perhaps 5-15 %.
- Without reuse, returning-turn misses get slower and AgentX would be flat or worse.
- **Only a run settles this** (section 5d, T5).

---

## 3. Serving integration: their adapter vs our tt-d-gen and runner

Their contract was written against tt-d-gen `a286b6221da5` (main of 10-14) and `jazpur/dsv4-replay-window 48b79127fb1`
(SC:3-4). Their queued DG.1 moves it to `jazpur/dsv4-disag @ 05e483801`: a 16-B record
`{slot, start, end, cached_prefix}` plus token-window ids (`MD/bringup/ledgers/galaxy_8x4-full/tasks.yaml:1850-1897`).
Neither is our tt-d-gen-delta.

| # | Their assumption | Ours | Verdict |
|---|---|---|---|
| 1 | 12-B header `{slot_id, actual_start, actual_end}`; proposed `global_write_start` (P.51, SC:145-189) | 12 B, static_assert (`engine/include/engine/pipeline/pipeline_types.hpp:52-63`); no `global_write_start` anywhere | Header compatible; P.51 replay unusable (fine: pass None) |
| 2 | `slot_id` is a plain slot: `assert 0 <= slot_id < num_users` (`adapter.py:476`) | Deploy sets `mark_last_chunk: true` (`prefill.json:79`) and `pd_decoder_cone: 2541` (`:67`). The slot word carries bit 28 (decoder chunk), 29 (marked), 30 (last) (`pipeline_types.hpp:70-80`). Our runner passes the raw word (`prefill_runner.py:202-208, 439-449`); our runtime strips it (`tt/v41/runtime.py:336-338`) | **INCOMPATIBLE**: shim splits the word; bit 28 → `last=True` |
| 3 | Token order: `ring_sdpa_reshuffle(kv_offset=actual_start)`, un-shuffled with `server_rows` | Deploy `sp_factor: 1` (`prefill.json:78`), so natural order. Every admit is cold from 0 and chunk-aligned (`prefill.json:25,47`), so their un-shuffle is the identity | Compatible |
| 4 | `start < end` (`adapter.py:474`) | `decline_cuts_prefill: true` (`prefill.json:64`) sends ONE empty chunk (`actual_end == actual_start`, `prefill_writer.cpp:83-88`); ours acks it only (`runtime.py:341-342, 511-530`) | **INCOMPATIBLE**: shim acks only |
| 5 | Decode cap = `actual_end // KV_BLOCK_SIZE x KV_BLOCK_SIZE`, `KV_BLOCK_SIZE` = 64 (`SET:1367`; `MD/tt/attention.py:660-670`); `PREFILL_END=cap` (`SET:1802`) | `kv_block_size: 128` (`prefill.json:35`). The migrated prefix `S'` is a multiple of 128, so cap = `S'` once their block is 128 | Needs `DS41_KV_BLOCK_SIZE=128` |
| 6 | Acks: per layer, `sink.layers_completed(g, g+1, slot, start, end)` after `ttnn.synchronize_device`, or D2H `outbound_socket_service_sync` (`adapter.py:325-332`) | 40 acks a chunk, counted (`prefill.json:32`). The host sink is a function `on_layer_complete(layer_idx, request_id)` (`prefill_runner.py:162-199`); the deployed transport is the sink (`PREFILL_LAYER_ACK_D2H` unset) | **INCOMPATIBLE API**: wrap the sink. Do NOT sync per layer (see note) |
| 7 | KV table: 5 token-addressed configs (`0_window_kv` Snapshot / 128, `1_compress_kv_r2`, `2_index_k_r2` fp8 192-B rows, `3_compress_kv_r1`, `4_index_k_r1` + aliases; `kv_contract.py:12-41`, SC:49-57) | Ring contract: 3 row-addressed configs. `0_swa_window` bfp8 TILE 17,408 B / chunk; `1_csa_unified` bf16 RM, rows [0,256) = window ring p%256 and row 256+w = entry w, 32,768 B; `2_index_k` bfp8 TILE 4,352 B; CP2 chip-major (`kv_migration.py:1-30`; `tt/v41/kv_export.py:7-11, 55-99`). Our KV Manager has no Snapshot type (`kv_manager/.../kv_config_view.hpp:59-70`) and pairs tables by name, id and chunk size (`kv_chunk_table_loader.cpp:24-52`, `migration_strategy_builder.cpp:92-165`) | **INCOMPATIBLE**: publish OUR export / table instead |
| 8 | Prefix reuse: a follow-up on the slot that holds the prefix (engine), or P.51 `global_write_start` replay | Deploy `prefix_reuse: false` ("a V4.1 slot cannot be rewound, every admit is cold", `prefill.json:25,47`). `d2p` is off. Reuse is runner-side (`V41_PREFILL_PREFIX_REUSE=1`, `V41_PREFILL_PREFIX_STORE_GB`; `tt/v41/prefix_reuse.py:1-68`), driven by bits 29 / 30 | **Missing in theirs**: correct but recomputes every turn from 0 |
| 9 | Runner kwargs / hooks | Ours passes `(inp, kv, slot_id, actual_start, actual_end, request_id, d2h_service, metadata_msg)`. Required: `compile`, `set_layer_completion_sink` / `set_d2h_ack_service`, `kv_migration_stages`, `build_kv_chunk_table`, `.config`. Optional: `on_services_ready`, `set_reuse_table`, `flush_acks`, … | Signatures compatible. They do not free `metadata_msg` (small per-chunk leak); ours does (`runtime.py:312-319`) |
| 10 | Mesh open: `FABRIC_PAYLOAD_SIZE` from their `DS41Config` metaclass (6,208 B), `l1_small_size` 24,576, torus XY | Our runner opens with the adapter's values and `PREFILL_FABRIC_MODE` | Set `PREFILL_FABRIC_MODE=2d_torus_xy`; register the adapter (`deepseek_v41_flash_d_p` is not in our `ADAPTER_PATHS`) |

**Note on acks (INFERRED; important for speed).**

- Their host-sink path calls `ttnn.synchronize_device` after every layer (`adapter.py:328-332`).
- Their walls rely on host / device overlap: enqueue 54-56 ms of a 71 ms chunk.
- A sync per layer would serialize host and device, plausibly ~100-120 ms a chunk instead of ~70.
- So: run the chunk, write our export, sync once, then emit the 40 acks. That is what our runtime already does: the
  export is complete at every chunk boundary. The alternative is the D2H ack path.

**Index keys: both sides are RoPE'd** (VERIFIED, correcting a possible misreading).

- Theirs: `rope_stock(k_norm(latent wk))`, `compressor.py:1231`.
- Ours: RoPE on the last 64 dims, `tt/v41/attention.py:416-424`.
- The "unrotated" in our `kv_export.py:11` and `kv_migration.py:17` means "no Hadamard H128" ("V4.1 has no H128"), not
  "no RoPE".
- Difference 1: their served row is fp8 e4m3 (192 B) of the bf16 key, while our ring reads bfp8 TILE of the bf16 key.
  Tap the bf16 key, as section 5a does, and the bytes match our recipe.
- Difference 2: our prefill has `V41_PREFILL_INDEX_FP4` default 0 (`attention.py:339`), so neither side fp4-rounds the
  served key by default.

---

## 4. Accuracy evidence (from the accuracy sub-study, citations on their tree)

**Goldens** (VERIFIED)

- Their own CPU reference `MD/reference/ds41_ref.py` at fp32 "native" numerics: weights dequantized exactly, fp8 / fp4
  activation quant off.
- Limits = `calib` 2.0 x the drift of the bf16 "official" numerics of the same reference
  (`models/demos/common/bringup/testing/e2e_limits.py:43-66`).
- The official-numerics reference matches DeepSeek's `inference/model.py`, but that was checked only on layers 0-3 /
  512 tokens (`ds41_ref.py:116-117`).
- Text: Tale of Two Cities (`MD/bringup/ledgers/galaxy_8x4-full/spec.yaml:222-226`). `agentic_cc` is perf-only.
- Rungs: `s10240`, `last` (51,200-token golden prefix plus one device chunk), `s56320` (11 chunks).

**Shipped default** (5,120, rung `last`, 40 layers, `RES/MB_ledger/MB.P9.json`, 2026-12-01; VERIFIED)

| Metric | Value / limit |
|---|---|
| `err_final_hidden` | 0.1334 / 0.2422 (pcc 0.9911) |
| top-5 overlap | 1.0 (limit 0.9943) |
| top-1 | 1.0 |
| `pcc_logits_tail` | 0.9947 |
| `err_layer` L39 | 0.5234 / 1.5332 (L39 swings 0.70-0.91 on rounding; DS41-188) |
| window_kv, worst | L18 0.191 / 0.276 |
| compress_kv | L14 0.127 / 0.305 |
| index_k | L14 0.089 / 0.292 |
| top-k overlap, min | L24 0.857 |
| determinism | 0.0 |

- Logit KL (`RES/FIX.20.json`, 2026-11-01, stale: before bfp4_mse experts and bf16 KV): `last` KL 0.0051 (limit 0.0097),
  top-1 0.9965.

**8,192 chunk** (P1.Z, VERIFIED): `err_final_hidden` 0.1348 / 0.2422 (`last`), 0.1391 / 0.2586 from 0.

**Precision choices** (`SET`, VERIFIED)

| Item | Choice |
|---|---|
| Routed experts | `bfp4_mse` (`:426`); `EXPERTS_PRECISION=glm`: LoFi, bfp8 x/h/y |
| Shared expert | LoFi, bfp8 weights |
| Dense weights / GEMM inputs | bfp8; HiFi2 |
| Activations | bf16 (`BF16_ACTIVATIONS=on`, `:388`); mHC / norm stats fp32 |
| Window KV | bf16 tiles, no fp8 step (`:966`) |
| Served compressed KV | bf16, post-RoPE, **not** fp4 q-dq (`:945`; `compressor.py:14-15`) |
| Prefill's own attention history | bfp4 (`:374`) |
| Index keys | scored as bfp8 (`:1028`); served as fp8 192-B rows (`:1013`) |
| Index query | bfp4 |
| TP partial sums | bf16 (`CCL_IMPL=fabric_bf16`, `:803`) |

**Decode validation** (VERIFIED)

- **Never run against a real tt-blaze decode.**
- `tests/bringup/contract/test_runner_smoke.py` uses their own prefill model as a "decode stand-in". It last passed
  2026-11-05 (`RES/P.23_runner_smoke.json`), before bf16 KV, fp8 index rows, the snapshot and decode mode. No current
  gate runs it.
- Decode mode:
  - Served bytes are bit-identical to `off` below P (MB.8: 10 cases).
  - Prefix-hit replay differs from a fresh prefill by up to 0.199 rel. This is approximate by design.
  - **The accuracy ladder never runs in decode mode.**
- `exact` mode was last gated in P.30 (2026-11-03): `err_final_hidden` 0.197, equal to `off`.
  - It is not in CV.1's records (off and decode only) and not in any current task gate. INFERRED: it may have bit-rotted.

**Open issues** (VERIFIED)

- FIX.11: layer-0 attention 0.0171 vs a 0.0033 limit.
- FIX.13 / DS41-141: L20 window-KV contract check, read as rounding.
- `unit_waivers`: tt-d-gen's 0.99 window-KV PCC rule fails at 0.989-0.990 on L18 / L35 / L38
  (`spec.yaml:212-221`).
- Step waivers on experts: 0.13-0.18 vs a 0.06-0.08 limit.

**Checkpoint** (VERIFIED)

- Their stack uses `deepseek-ai/DeepSeek-V4.1-Flash` rev `5254448103b6254fc646dacbca1cbbf20e9216c1` (README:147;
  `spec.yaml:228`). Our ring serves `DeepSeek-V4.1-Flash-1017` rev `1bae0e10…`.
  - Same tensor names; different weights.
  - 1017's `model.py` adds `act_quant(o)` FP8 before `wo_a`, which neither device path emulates (memory note
    dsv41-1017-bringup, DS41F-0077).
- So **none of their accuracy numbers transfer**. DS41F-0181 already showed that a cross-checkpoint golden mimics a
  numerics defect.

---

## 5. Port plan: their prefill on host 30, our ring 31 / 29 / 48

### (a) Cheapest wiring: their model + OUR runner + OUR export / table + a shim runtime

**Do not use their `kv_contract.py` for migration.** Keep it only as the model's private state: their history gathers
read the served slabs every chunk. Publish our `V41KvExport` and table, unchanged code from `tt/v41/kv_export.py`.

**New module.** `models/demos/deepseek_v3_d_p/tt/v41/dnij/runtime.py` (about 300-400 lines), plus a registration in
our `ADAPTER_PATHS`. It wraps their `DS41PrefillRuntime` (`adapter.py:170-604`):

1. **`prefill_chunk(word, start, end, ...)`**
   - `slot, _ = split_slot_word(word)`; `last = decoder_chunk_flag(word)`.
   - Empty chunk (`end <= start`): 40 acks, nothing computed.
   - Otherwise their `_run(..., acks=False, last=last)`, then the export writes below, ONE `ttnn.synchronize_device`, then
     40 × `sink(g, request_id)`.
   - Free `metadata_msg`.
   - Cold start: on chunk 0, `exp.zero_slot(slot)`, as our runtime does.
2. **Export of entries and index keys (KV sources 2 / 8 / 14 at ratio 2, 20 at ratio 1)**
   - Tap point: their `TtCompressor.write` (`compressor.py:1283-1330`). In the default branch (`STATIC_TABLES=off`,
     `CKV_FORMAT=bf16`) it already has `rm = self._gathered(t, valid)`.
   - `rm` is the chunk's bf16 ROW_MAJOR rows, natural order, every chip: `[chunk/r, 512]` for ckv and `[chunk/r, 128]`
     for the key, with rows past `valid` zero.
   - Wrap `cache.write` for the source layer:
     - ckv: `attn._write_rm(exp.ent{2,1}, …)` path (tilize where needed);
     - key: `typecast(tilize(k), bfloat8_b)`, then our `_write_entry_rows` (`kv_export.py:338-378`).
   - The bytes equal our recipe: bfp8 of the bf16 RoPE'd key; bf16 entries.
   - Layer 20 under `exact` runs `kv_only` on skipped chunks (`MD/tt/model.py:925`), so its entries are written every
     chunk.
   - The re-index layers' keys are aliases in our table already.
3. **Export of windows, per layer, after the layer's write**
   - Their per-layer 128-row snapshot slab `st.window[i].snap`: bf16 RM, position p at row p % 128, rows
     `[cap - 128, cap)` (`kv_contract.py:30-41`; `adapter.py:344-348`).
   - With cap = `S'`, a multiple of 128, the snapshot is in natural order, so it is exactly our 128-row carry.
   - Tilize it, then:
     - layers 0 / 1 → `typecast` bfp8 → `fill_cache_for_user_(exp.swa, …, update_idx=(E-128)%256)`;
     - layers 2-39 → `_write_window` (CP2 halves) (`kv_export.py:276-318`).
   - Snapshots are written only on chunks where `last` is not False, or in decode mode (`model.py:1554`). Under `exact`,
     the burst's last chunk is always a decoder chunk (policy L), so the windows of all 40 layers are present at the seal.
4. **CP2 at chunk 5,120: a required code change.**
   - `_write_entry_rows` asserts `e0 % (2 x ic) == 0` with ic = 8 x `V41_EXPORT_IDX_SHARD` = 512 (`kv_export.py:83-88, 362`).
   - At ratio 2 a 5,120 chunk starts at e0 = 2,560 x k, which fails for odd k. Ratio 1 (e0 = 5,120 x k) passes.
   - Fix: split the key rows at 1,024-row block boundaries, or pad to an aligned window. About 30 lines plus a host test.
   - Or use their 8,192 chunk: e0 = 4,096 x k, aligned. Measured faster for cold (91.7k vs 78.5k tok/s at 51,200), but a
     returning turn pays 8,192 rows.
5. **Settings**

   | Setting | Value |
   |---|---|
   | `DS41_KV_BLOCK_SIZE` | 128 |
   | `DS41_DECODER_SKIP` | `exact` (see b) |
   | `DS41_SKIP_TAIL_START` | `end`, so their last-start check (`model.py:1696-1716`) does not refuse our cone 2,541. Their check assumes 2,668; ours is enough for the window rows, see b |
   | `DS41_ENGRAM_TABLE` | `resident` |
   | `DS41_POS_DYNAMIC` | `on` |
   | `PREFILL_FABRIC_MODE` | `2d_torus_xy` |
   | `PREFILL_SP` / `PREFILL_TP` | 8 / 4 |
   | `PREFILL_CHUNK_SIZE` | 5,120 |
   | `PREFILL_MAX_SEQ_LEN` | a multiple of 5,120 that covers the ring: 1,049,600 = 205 x 5,120 for the 1M recipe (their runtime asserts `m % c == 0`) |
   | `V41_EXPORT_CP2*` | as today |
   | tt-d-gen `chunk_size` | 5,120; `pd_decoder_cone` 2541 and single chunk unchanged |

6. **`compile()`**: also warm one marked (decoder) chunk and one empty chunk. Their `compile` warms only their own
   chunk kinds (`adapter.py:356-443`). Otherwise the first request builds programs.
7. **Weights**: their `model_path()` / `expert_cache_dir()` read the bring-up spec (`adapter.py:94-111, 624-629`). Point a
   copied spec (`BRINGUP_SPEC`) at our 1017 checkpoint and a fresh expert-cache directory. Never reuse their rev-5254448
   cache.

### (b) DECODER_SKIP choice

| Option | Prefill cost | Ring side | Verdict |
|---|---|---|---|
| `decode` (their measured mode) | lowest: every chunk is the ladder's | Decoder windows 21-39 are never produced. The ring must replay R ≥ 2,541 tokens (`pd_migrate_tail` 2541, no cone: today's "tree A" contract). DS41F-0073 measured that replay at 2.3 s, 69 % of TTFT at 4k. DeepSeek's bounded 128-row replay would need ring work and is approximate | Only as a first hand-off smoke test: zero decoder involvement, the old tt-d-gen config |
| **`exact`, `last` = bit 28** | + one 40-layer chunk a request (~145-165 ms at ≤ 131k, INFERRED) | Matches our deployed `pd_decoder_cone` policy L: the ring replays < 128 tokens | **Recommended.** Cone 2,541 is enough for windows: the KV row of layer 20+k at p depends on layer 20+k-1's output, exact from start + k x 127, so the rows `[E-128, E)` of layer 39 need E - start ≥ 2,541. Their 2,668 (`model.py:1660-1664`) is 127 conservative. Risk: not gated since 11-03 |
| `off` | ~2-2.4x a chunk (all 40 layers always) | Same contract as `exact` | Fallback if `exact` misbehaves: still ~2.5-3x faster than ours cold (INFERRED) |

### (c) Build needs

1. **Worktree** of `865069aa97c`, for example at `/home/ttuser/sdawle/tt-metal-dnij`.
   - `git submodule update --init --recursive`. `tt_ops_code_gen` is needed only for their fork tests.
   - `./build_metal.sh` (Release), then `./create_venv.sh` for `python_env` (README:130-135).
   - This is a separate build: their tree is main of 11-30 plus forks, and nothing of ours is cherry-picked.
   - Our 23 C++ files on top of main of 10-15 (fabric pipeline builder, `sd_mesh_command_queue`, sparse_sdpa sink) are
     for V4-Flash and multi-mesh pipelines. A single-rank prefill does not need them (INFERRED).
2. **Python overlay into that worktree**, ours replacing theirs:
   - `models/demos/common/prefill/` (runner, `prefix_reuse.py`, adapter registry);
   - `models/demos/deepseek_v3_d_p/tt/v41/kv_export.py` and `decoder_cone.py`;
   - vendored helpers that their tree lacks: `DRAMZeroFill` from our `deepseek_v3_d_p/utils/kv_cache_utils.py`, and
     `TtCSA._write_rm` / `_write_rm_pieces` from our `tt/v4/attention/csa.py:915-960`;
   - the new `dnij/runtime.py`.
   - The ttnn APIs our runner and export use exist on their tree (grep): `inbound_socket_service_sync`,
     `outbound_socket_service_sync`, `D2HStreamService`, `overhang_size_bytes`, `KvChunkAddressTable`,
     `export_to_protobuf_file`, `fill_cache_for_user_`, `init_kvpe_cache`.
3. **Host resources on host 30:**
   - About 200 GB host RSS with resident engram, plus 10-27 GiB driver leak per device open (README:162, 270).
   - Disk for a 1017 bfp4_mse expert cache: size unverified; their master was 612 GB for two layouts on 11-08. Host 30
     has filled its disk before.
   - First load builds the expert cache at ~145-195 s a layer, about 2 h (DS41-199).
   - Normal load 214-260 s.
4. **DRAM.** Their 40 layers plus 8 slots at 1M use 23.3 GiB of 31.8 GiB a chip (`RES/PK8.1_report.md:54-70`). Our
   replicated export adds per slot per chip ~0.74 GiB at 256k capacity and ~2.85 GiB at 1M (INFERRED from the shapes in
   `kv_export.py:13-22`). That fits 1 slot at 1M, or about 8 at 256k.
5. **Firmware / KMD.** Main of 11-30 on our pods' tt-kmd 2.12: unverified. Check on the first open.

### (d) Risks and test sequence

**Risks, highest first**

1. **Checkpoint.** All their accuracy evidence is on rev 5254448, not 1017. Re-baseline on our 1017 golden only.
2. **Never run with a real decode.** Their `exact` path has not been gated since 11-03.
3. **Precision below ours** in places: bfp4_mse experts, bfp4 prefill history, bf16 TP sums, bfp4 index query. Our
   9-prompt gate decides.
4. **Intermittent device hang** DS41-283: about 1 in 2,400 chunks. It was fixed by capping 120-core programs, but rule
   18 of 12-01 allowed 120-core non-matmul programs again ("if it recurs, re-check"). AgentX runs tens of thousands of
   chunks.
5. **Returning turns regress without a reuse port** (section 2.4).
6. **The CP2-5,120 writer change** (a4) and the **per-layer sync trap** (section 3 note).
7. **Host stalls**: about 8 % of chunks +6..24 ms (DS41-457). Minor.

**Tests** (run the control first: our own prefill on the same input and golden):

| Test | Where | What | Pass bar |
|---|---|---|---|
| T0 | CPU, stub ttnn | Shim unit tests: slot-word / bit-28 mapping, empty-chunk acks, sink wrapper; CP2 writer at e0 = 2,560 vs a torch model of the ring's chip-major layout | Exact |
| T1 | host 30, model only | `/mnt/tt-data/sdawle/dsv41_golden/prefill_trace_n4096_1536_L40_1017` (being generated in DS41F-0181): one partial chunk under `off` and `exact` (`last=True`). Read our export back with `kv_export.read_back`; PCC per tensor (windows L0-39, entries / keys 2 / 8 / 14 / 20) with `compare_golden.py` | ≥ our prefill's numbers on the same golden minus noise (control run first) |
| T2 | host 30 | A 3-4 chunk prompt (about 16-20k, real text): `exact` with the last chunk marked vs `off`; and theirs vs our prefill's export on the same ids | All-layer windows at E nearly identical between `exact` and `off`; cross-stack PCC reported |
| T3 | host 30 | Table read-back in the style of `tests/pcc/test_v41_kv_export.py`: every (config, layer, 32-row chunk, slot) entry's bytes equal the device tensor's, including an odd chunk index and both CP2 halves | Byte-exact |
| T4 | 30 → 31 / 29 / 48 | Our 9-prompt gate, tt-d-gen with `chunk_size` 5,120, cone 2541 single, kv_block 128, `mark_last_chunk` on | 9 / 9 as today |
| T5 | same | AgentX C20 1P vs baseline TTFT 4.66 / 12.62 / 21.66 s; split pre / run / post with `v41ax_logs/ttft_join_20261201.py` | Report; expect a P50 win only with reuse ported |

### Effort (engineer-days, INFERRED)

| Step | Work | Days |
|---|---|---|
| S1 | Worktree, build, venv, spec override to the 1017 checkpoint, expert-cache build (mostly waiting) | 0.5-1 |
| S2 | `dnij/runtime.py` shim, compressor and snapshot export taps, adapter registration, warm-up kinds | 1.5-2.5 |
| S3 | CP2 writer for 5,120, plus T0 | 0.5 |
| S4 | T1-T3 accuracy and table | 1-1.5 |
| S5 | T4 end-to-end 9 prompts (pod availability permitting) | 0.5-1 |
| S6 | T5 AgentX C20 | 0.5 |
| S7 | Prefix reuse for their model. H1: per-slot window-carry checkpoints at chunk boundaries from their 192-row `WindowRing`, plus skip / resume. H2: a host store of their TP-dedup served rows plus our export rows, restore through their writers. Without this, returning turns are ~1.9-2.1 s vs our 1.27-1.45 s | 3-5 |

- **To a first end-to-end AgentX number: ~5-7 days.**
- **To a TTFT win on returning turns: ~8-12 days.**
- A `decode`-mode smoke test (T1 / T4 with tt-d-gen's tree-A config, R ≥ 2,541 on the ring) can come about 1 day
  earlier, as a hand-off check only.
