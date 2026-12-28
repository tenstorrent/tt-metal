# GLM-5.3 prefill on Wormhole: implementation plan

Status: plan only, nothing implemented or run (2026-12-24). Numbers marked *est.* are arithmetic, not measurements.

**Goal.** Bring the DeepSeek V4.1 prefill scheme (sequence split over all 32 chips, experts spread over all 32 chips,
no pipeline inside a Galaxy, KV handed to a separate decode) to GLM-5.3 on Wormhole Galaxies, feeding the existing
decode in `tt/decode/`. Today decode replays the prompt through its own step (about 30 tok/s, `demo/server.py`).

**Approach.** Reuse `models/demos/deepseek_v3_d_p`, which already runs this scheme for GLM-5.3 on Blackhole (sequence
over 8 rows, tensor over 4 columns, 5120-token chunks, indexer reuse, MTP). The work is a Wormhole port of its ops and
settings, plus the hand-off to our decode. Do not write a second model.

## 1. Decisions needed first

1. **Hardware: two extra Wormhole Galaxies for prefill.** The routed experts are 408 GB in bf4. One Galaxy has 412 GB
   of DRAM, so prefill needs two. Decode already fills its two, and it stores experts as TP8 / TP16 slices where this
   scheme needs whole experts, so the weights cannot be shared. Two copies (816 GB) do not leave room on two Galaxies
   (824 GB) for anything else. Without extra Galaxies, this can be developed by stopping decode, but not served.
2. **Target context.** This plan targets 32k tokens first and 128k after. Decode defaults to 4096 (`GLM53_MAX_SEQ`),
   and must be raised for fast prefill to matter.

## 2. Layout

Two ranks, one Galaxy each, pipelined. Inside a Galaxy every chip works on the same layer.

| | Rank 0 | Rank 1 |
|---|---|---|
| Layers | 0-37 (3 dense, 35 MoE) | 38-77, then MTP layer 78 up to its KV and index keys |
| Layers with an indexer | 11 | 10, plus the MTP layer's |

Layer 38 runs its own indexer, so no top-k picks cross the boundary: only the hidden state and chunk metadata do.
Unlike DeepSeek, no layers can be skipped: every GLM layer owns a KV cache. Without MTP, layer 77 stops at its KV.

Per chip, for a 5120-token chunk:

| Piece | Split |
|---|---|
| Residual | `[640, 1536]`: tokens over 8 rows, hidden over 4 columns |
| Attention queries | 160 tokens, all 64 heads (all-to-all over the columns, as the Blackhole path does) |
| KV cache | bf16, 1152 B a token, each row stored on one of the 32 chips |
| MoE | 8 whole experts a chip; 4 columns are 4 dispatch groups of 64 experts |
| Other weights | split over the 4 columns; only `wkv_b1` / `wkv_b2` replicated |

DeepSeek's full-width residual (`OWN_ROWS`) is left for phase 6: it is an optimization, and costs DRAM we are short of.

**DRAM per chip** (*est.*, of 12.88 GB; experts bf4, the rest bf8):

| | Rank 0 | Rank 1 |
|---|---|---|
| Weights and embedding | 9.0 GB | 10.1 GB |
| One 128k KV + key slot | 0.19 GB | 0.20 GB |
| Left for trace, gather and MoE buffers, more slots | about 3.7 GB | about 2.6 GB |

## 3. What blocks each op on Wormhole

| Op | Finding in the code | Plan |
|---|---|---|
| `sparse_sdpa` | `TT_FATAL` Blackhole-only | Lift the gate, bf16 KV and q only (fp8 is Blackhole's), rework core grid, L1 and read sizes for 8x9 cores |
| `indexer_score`, `ring_indexer_score_dsa` | `TT_FATAL`; the blocked multiply in `indexer_mul_custom.h` is compiled only for Blackhole | Lift the gate; use plain `mul_tiles_bcast_cols` on Wormhole first, then port the blocked multiply |
| `topk_large_indices` | `TT_FATAL`; its `topk_xl` low-level kernels exist only for Blackhole | **Largest gap.** New Wormhole program: histogram select on the RISC-V cores (below) |
| `sparse_kv_dispatch` | Has a non-Blackhole path (no stamped arrivals) | Test it; not needed until phase 5 |
| MoE block (`moe_block`) | Experts hand-placed for a 10-row Blackhole grid | Do not port. Use `TtMoe`, which has a Wormhole path |
| `TtMoe` routed experts | Wormhole path is a Python loop: extract, FFN, insert per expert | Correct but slow; replaced in phase 5 |
| `unified_routed_expert_ffn`, `all_to_all_matmul` | The first is used on Blackhole only by `TtRoutedExpert`; the second is enabled only there | Leave off; the existing fallbacks run |
| Matmul configs | `_resolve_mm_cfg` returns nothing off Blackhole | Default configs first, tuned for 8x9 in phase 5 |

**Top-2048 select.** Decode's `fused_lightning_select_kv` already does an exact radix select on Wormhole, but for at
most 32 queries with all cores sharing each one. Prefill has 160 queries a chip, so give each core whole queries and
no cross-core rounds: histogram the top 8 bits of the bf16 scores, find the threshold bin, resolve it with a second
pass, then emit indices in the order and with the sentinels `topk_large_indices` uses. At 10 cycles a key a pass
costs about 0.7 ms a layer at 32k tokens and 2.9 ms at 128k (*est.*), on 21 of 78 layers.

**Fabric.** A token row is 12,288 B and Wormhole's packet limit is about 7.6 KB, so rows go as two packets.
The older `dispatch` / `combine` already loop over the maximum packet size, so start with those. `dispatch_fabric2d`
hard-codes Blackhole's 8 DRAM channels (`dispatch_fabric2d_kernel_interface.hpp:78`), so it needs a port first.
The code uses one link a direction off Blackhole; the Galaxy has four, so raising that is a phase 5 item.

## 4. Phases

Each phase ends in a test that must pass before the next. Phases 1 and 2 are independent and can run in parallel.
Device tests need the decode server stopped (it holds both Galaxies while it runs).

### Phase 0: references and scaffolding

- Add `GLM53WormholeAdapter`, a subclass of `GLM53Adapter`: `moe_impl = "ttmoe"`, bf16 KV cache, bf4 experts,
  fabric-2D transport and the fused collectives off, its own weight-cache path. Register it as `glm_5_3_wh`.
- Generate references on the host, since the golden traces (`/mnt/weka`) are not on this machine: layers 0-6 on a
  real 5120-token prompt, saving inputs, outputs, KV rows, index keys and top-k picks. Build them from the existing
  `deepseek_v3_d_p/reference/glm_5_3/block.py`, not from HF: transformers 5.12.1 ignores the checkpoint's
  `indexer_rope_interleave: true`, and its picks differ (85% overlap at 4096 tokens on layer 0). Shared
  layers have no indexer weights in the checkpoint; pass the previous full layer's weights and picks (`indexer_topk`).
- Second reference, for all 78 layers: read back the KV and key caches decode writes for a prompt it replays.
- Files: `deepseek_v3_d_p/tt/runners/adapters/glm_5_3_wh.py`, `common/prefill/adapter.py`,
  `glm53/tools/make_prefill_reference.py`.
- **Done when:** the adapter builds a 4-layer model on one Galaxy, and references load.

### Phase 1: attention ops

1. `indexer_score` on Wormhole, single chip.
2. The histogram top-k, single chip.
3. `sparse_sdpa` on Wormhole with bf16, single chip.
4. The three chained with the ring gather on 8x4, for a full and a shared layer. Shared layers use the plain
   whole-prefix KV gather for now.
- Tests: the existing op tests, un-skipped for Wormhole with bf16 cases, plus `test_sparse_mla.py -k glm_5_3`.
- **Done when:** top-k picks equal a host top-k on the same scores (ties aside), and attention PCC is at least 0.995
  (the adapter's existing bar) for layers 2 (full) and 3 (shared), at 5k and 32k cached tokens.

### Phase 2: MoE

1. Dispatch and combine on Wormhole at 6144 hidden, including rows split over two packets.
2. `TtMoe` for one real layer, with the Wormhole expert loop.
3. Size the per-expert token capacity from real prompts. The average is 160 tokens an expert a chunk, but hot experts
   take far more, and the dispatch kernel **silently drops** tokens past its buffer capacity (`tt_dispatch.py:87`).
   Add a check that turns overflow into an error in tests.
- **Done when:** layer 3 on a real 5120-token chunk reaches PCC 0.971 (the adapter's bar) against the host, no overflow.
  Compare with `fused_experts_prefill` too, which is already verified on Wormhole.

### Phase 3: the full model, correct but slow

1. Layers 0-6 on one Galaxy against the phase 0 reference, then all of rank 0.
2. Two ranks: reuse the `prefill_runner` pipeline with a Wormhole two-Galaxy descriptor
   (`dual_wh_galaxy_8x4_two_mesh.textproto` is a starting point).
3. Padded last chunks, multi-chunk prompts, and tracing.
4. MTP layer 78's KV and keys.
- **Done when:** every layer's KV and key caches match decode's replay of the same prompt, with PCC recorded per layer
  and no sudden drop between layers; and a hand-off through host files gives the same first 64 greedy tokens as replay.
  Rounding can flip a near-tie, so check any mismatch against the logit gap.

### Phase 4: hand-off to decode

GLM's hand-off is about 97 KB a token in bf16, some 30 times DeepSeek's: 0.4 GB at 4k tokens, 3.2 GB at 32k. DeepSeek
needed 5.5-11.8 s to read 3.35 GB back, so sending it all at the end would cost more than the prefill.

1. **Decode import:** `commit_prefill(pos, rows)` on the decode pipeline. It writes each layer's `kv_cache` and each
   `IndexerState.key_cache` (including mirrored key caches), replicated over the stage's 8 chips, then sets `pos`.
2. **Convert** layouts: gather the 32-way striped rows into order and tilize the keys. The key bases differ: prefill
   stores index keys Hadamard-rotated, and `glm53/tt` has no such rotation. Undo it with `rotate_index_keys` (its own
   inverse) at the hand-off; the `index_hadamard = False` switch only supports indexers without RoPE, not GLM's.
   Check the RoPE column order of the KV rows as well. A wrong basis passes every shape check and quietly ruins the
   top-k or the attention.
3. **Protocol:** adapt DeepSeek's `d_p_wire.py`, sending each layer as soon as its chunk finishes, not at the end.
4. **Replay one token, not 128.** GLM has no sliding window: prefill tokens `0 .. N-2`, let decode run token `N-1`.
   With DFlash2, the drafter's context is also needed, so start with MTP.
5. **Fabric push:** port `kv_fabric_push` from the DeepSeek branch if all four Galaxies are cabled. Send one copy per
   decode stage and broadcast it inside the stage, instead of eight copies over the slow link.
6. **Server:** `--prefill-url` in `demo/server.py`. Prompts under a threshold, and short new turns, keep using replay.
- **Done when:** output matches phase 3's file hand-off, and the server falls back to replay if prefill is unreachable.

### Phase 5: performance

Profile first, then in this expected order:

1. **Local experts.** Replace the Python loop with one op that reads each expert's weights once a chunk. Start from
   `fused_experts_prefill`, which runs on Wormhole, extended to whole experts and dispatched tokens.
2. **KV reads.** 160 queries x 2048 rows x 1152 B is 377 MB a layer a chip, about 2 ms at 200 GB/s (*est.*).
   Nearby queries pick many of the same rows, so read shared rows once and keep them in L1.
3. **Shared layers.** Turn on `sparse_kv_dispatch`, so 57 of 78 layers fetch only the rows they need.
4. **Links and matmuls.** More fabric links, ring topology, and matmul configs for the 8x9 grid.
5. **A 1024-token trace** beside the 5120 one, so short prompts do not pay for a whole chunk. 1024 is the smallest
   chunk this split allows (32 rows a chip).

Target: **0.4 s a chunk a Galaxy**, so about 13k tok/s once the pipeline is full, and about 3.2 s for a 32k prompt. My
estimate of what is reachable is near 0.28 s: 3 ms for shared attention, 4.5 ms with an indexer, 3 ms for a MoE.
Blackhole's measured time is about 0.235 s for all 78 layers on one Galaxy.

### Phase 6: optional

- **Full-width residual (`OWN_ROWS`).** It saved DeepSeek about 8% a chunk, part of it from residual streams GLM does
  not have. Replicating the q and kv projections costs about 1.6 GB a chip; replicating `o_proj` as well costs
  4.9 GB and does not fit.
- Prefix cache, and packing several users' chunks into one forward (both exist in the shared runtime).

## 5. Main risks

| Risk | Early check |
|---|---|
| The top-k port is slower than estimated | Phase 1.2 in isolation, at 32k and 128k. Fallback: port the Blackhole SFPU kernels |
| L1 is too small for 64 heads in `sparse_sdpa` on 72 cores | Phase 1.3. Fallback: process 32 heads at a time |
| The older dispatch / combine do not run at GLM's size on the Galaxy's 2D fabric | First task of phase 2 |
| bf4 experts lose accuracy over 78 layers | Decode already uses bf4, so compare with decode, not only with the CPU reference |
| Expert load is uneven, so one chip sets the pace | Count tokens per chip on real prompts in phase 2 |
| DRAM on rank 1 | Move the boundary to layer 42, the next layer with its own indexer |

## 6. First steps

1. Confirm the hardware decision in section 1.
2. Write the reference generator (host only, so it can run beside the decode server).
3. Start the histogram top-k and the dispatch / combine test: they settle the two largest unknowns.
