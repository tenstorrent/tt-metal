# ssinghal 0.25.0 prefill state -> our ring's KV hand-off contract (DeepSeek-V4.1-Flash)

Date: 2026-12-02. Read-only code review plus host-side code; no device runs. Every claim below is tagged **VERIFIED**, meaning
read in the code at the cited line, or **INFERRED**, meaning derived from code or docs but not traced end to end or measured.
Nothing here is MEASURED on a device.

Path prefixes:
- `THEIRS` = `/home/ttuser/sdawle/ssinghal_review/tt-metal-0.25.0/models/demos/blackhole/deepseek_v41_flash/`
- `OURS` = `/home/ttuser/sdawle/tt-metal-ssport/models/demos/deepseek_v3_d_p/`
- `RING` = `/home/ttuser/sdawle/tt-blaze-1017-serve/blaze/`
- `REF` = `/mnt/tt-data/ssinghal/deepseek-v41-flash-1017/inference/model.py` (the checkpoint's reference)
- `SRV` = `/home/ttuser/sdawle/ssinghal_review/tt-inference-server-0.25.0/`

Code in this directory:
- `extract.py` runs inside their server (`M`) and reads one user.
- `repack.py` is host-only and converts to our tensors.
- `test_ssport_repack.py` has 12 CPU tests, all passing. It builds a synthetic copy of their layout using their own
  `kv_paged.py`, reads it back, repacks it, and checks every chunk the real `kv_export.table_rows` asks for. Both plain and
  CP2 layouts are covered.

---

## 0. Short answers

| Question | Answer |
|---|---|
| Does their pool hold window rows for all 40 layers? | **Yes.** There is one ring region per built layer (`n_ring_layers = len(layer_ids)` = 40). The prefill sink writes every layer's rows, including layers 0 and 1. VERIFIED: `THEIRS tt/dsv41_model.py:201-216, :245, :262`; `tt/prefill_handoff.py:214-216`. |
| How many positions does the ring hold? | The last **R = `pool.ring_rows`** positions, with position p at ring slot **p % R**, not p % 128. R is **288** on a spec-capable build, which includes the b16-1m entry. VERIFIED: `prefill_handoff.py:64, :85-86`; `tt/spec_policy.py:20, :173, :195-196`. That b16-1m actually runs with spec on is INFERRED: `DSV41_SPEC_MAX_CTX=1048832` in the catalog plus `generator_vllm.py:296`. The build log line `prefill drafter taps ... (ring rows N ...)` at `dsv41_model.py:223` confirms it. |
| Are their compressed entries the same quantity as ours? | **Yes**, up to precision. Both are the compressor's pooled latent: wkv/wgate, fp32 softmax over the 2 tokens of a non-overlapping group, cast to bf16, compressor RMSNorm, then RoPE on dims 448..511 (adjacent pairs) at position j * ratio with the compress family (theta 160000, YaRN x16, unit magnitude). VERIFIED: theirs `prefill_attention.py:238-282` (ratio-2 pooling as sigmoid of the score difference, :277; RoPE :281); ours `OURS tt/v41/attention.py:300-326` with the entry table at positions `arange * rate` (`OURS tt/mla/heavily_compressed_attention.py:186-215`); reference `REF:458-485, :755-759`. **Storage differs:** theirs is fp8_e4m3 per element, ours bf16 (see M3). |
| Are their window rows the same quantity as ours? | **Yes.** Both are `kv_norm(wkv(x))` with RoPE on dims 448..511 (adjacent pairs, the layer's RoPE family). VERIFIED: theirs `prefill_attention.py:449-451, :476-478`, `tt/fuse_attn.py:226-247` ("RoPE on dims 448..511"), `tt/attention.py:4-15`, `tt/loader.py:32-39`; ours `OURS tt/mla/heavily_compressed_attention.py:848-888`. Storage: fp8_e4m3 on their side, bf16 or bfp8 on ours. |
| Are their index keys rotated? | **RoPE'd: yes**, on dims 64..127 (adjacent pairs) at position j * ratio. **No Hadamard**, and neither side has one. Our contract's word "unrotated" means **no H128 Hadamard**, not "no RoPE". VERIFIED: theirs `tt/prefill_sparse.py:777-792`, `tt/indexer.py:8-10`; ours `OURS tt/v41/attention.py:383-428`; ring `RING models/deepseek_v4_1_flash_4_GLX/kv_migration.py:17` ("unrotated: V4.1 has no H128") and `RING ops/v41_index_k_branch/op.py:6-22`. |
| What fp4 quant-dequant do their index keys get, and does our ring expect it? | Theirs reproduces the reference `fp4_act_quant(k, 32)`: per 32-wide block, scale = 2^ceil(log2(amax / 6)) (e8m0), values rounded to e2m1 {0, .5, 1, 1.5, 2, 3, 4, 6} x scale. The prefill FIFO holds bf16; the decode slab holds bfp8, which is exact for these values. VERIFIED: `prefill_sparse.py:791-792`, `indexer.py:569-580`, `dsv41_model.py:728`; reference `REF:544-546`. **Our ring does not reproduce it**, for k or for q. VERIFIED: `RING ops/v41_index_k_branch/op.py:10`, `RING ops/v41_indexer_q_dram/op.py:10`. Our prefill applies it only with `V41_PREFILL_INDEX_FP4=1`, default off (`OURS tt/v41/attention.py:339, :425-426`). The keys are still consumable: fp4 keys are closer to the reference, and scores against our un-simulated q change slightly. See M6. |
| Ratio-4 / HCA layers? | **None in V4.1.** `compress_ratios` is `[0,0, 2 x18, 1 x20, 0,0,0]`: 0 = window only (layers 0, 1 and the 3 MTP layers), 2 = layers 2..19, 1 = layers 20..39. VERIFIED: checkpoint `inference/config.json`. |
| What does our contract need that their state lacks? | Nothing for the three groups. Their state has no compressor partial state usable by us (`prev_cs` is their decode carry, `prefill_handoff.py:226-252`), and we do not need it: E is a multiple of 128, so groups are complete, and the ring replays [E, n). **Two practical gaps:** (a) with a prefix-cache hit, their ring rows exist only for the replayed tail, at least the last 128 positions, while we need [E-128, E), up to 256 back (M2); (b) on a plain build (R = 128) the ring cannot serve E < n (M1). |

---

## 1. Their per-user state: where a user / position lives

**Mesh and users.** VERIFIED. The mesh is (4, 8). Mesh rows are users; mesh columns are tensor parallelism. `M.m.U` users per mesh row (U = 4 on b16-1m). Global model user `p` maps to mesh row `p // U`, in-row user `u = p % U`. Device index of (row r, column c) is `r * 8 + c`; their own reads use `get_device_tensors(t)[r * cols]` (`prefix_cache.py:399, :428`; `prefill_handoff.py:405`). Sources: `paged_ops.py:93-95`, `dsv41_model.py:172-179`.

**Pool.** One tensor, `pool.pool` [1, 1, total_rows, 512] ROW_MAJOR DRAM, **replicated over the 8 columns**. Each mesh row holds its own users' data. VERIFIED: `paged_ops.py:4-17, :72-87`, `kv_paged.py:240`; stage and scatter use `ShardTensor2dMesh(dims=(0, None))` (`paged_ops.py:180`, `prefill_handoff.py:42`). There is no column sequence sharding; `KV_SEQSHARD_DESIGN.md:3` says "Nothing implemented". Dtype is **fp8_e4m3** for b16-1m: `DSV41_POOL_DTYPE=fp8` and `DSV41_FP8_SERVING=1` set `DSV41_PF_PAGED_FP8=1` (VERIFIED: `tt/common.py:44-52`; catalog `SRV release/dsv41_flash_rel6/model_spec.json` entry `deepseek_v41_flash_b16_1m`). In an fp8 pool, rows never written are **uninitialised**, not zero (`paged_ops.py:80-87`). The bf16 -> e4m3 write rounds to nearest even, saturates at 448, keeps subnormals down to 2^-9 and flushes smaller values to 0 (VERIFIED: `tt/paged_kernels/row_scatter.cpp:15-46`). Reading back with `paged_gather_rows` is exact, subnormals included (`paged_ops.py:388-391`).

**Pages.** Rows [0, NP * 320): a page covers 128 tokens with layout `[src2 64 | src8 64 | src14 64 | src20 128]`, so your understanding of the 320-row page is VERIFIED (`paged_ops.py:15, :27-31`; `kv_paged.py:214-236`). Entry j of source s with ratio r_s lives at `page_table[j // (128 / r_s)] * 320 + {0, 64, 128, 192}[s] + j % (128 / r_s)`. One allocator per mesh row, keyed by the **global** p: `pool.allocs[p // U].pages[p]`, or `pool.table_host()[p]` (int32, -1 padded) (`paged_ops.py:126-130`, `kv_paged.py:295-304`). With the device prefix cache on, several users' tables can point at the same shared pages; reading through the table handles that (`APC_PAGED_DEVICE_INTERFACE.md` section 5.4).

**Window ring.** Rows from `ring_origin = NP * 320`. Ring row of (ring slot l, in-row user u, position p) = `ring_origin + (l * U + u) * R + p % R`. Ring slot l of layer L = `M.m.attns[L].ring_slot`, which is L's index in `layer_ids`, so l = L on the 40-layer build. VERIFIED: `paged_ops.py:16, :145-146`, `dsv41_model.py:245`, `paged_attention.py:43-45`. The sink writes positions `pos >= S - R` of each computed chunk, with S the real length of the call (`prefill_handoff.py:85-86`). Bounded replay (`DSV41_PF_REPLAY`, default R_replay = 2560) runs layers 21..39 only on the last 2560 tokens, which still covers the last 288 (INFERRED: `tt/replay_cfg.py:1-40`).

**Compressed latents.** Owner layers 2/8/14/20 scatter their RoPE'd latents into the pages, before the attention in read mode (`prefill_handoff.py:185-193, :219-225`; `prefill_sparse.py:1376-1380`). Consumer layers own no rows.

**Index keys**, two places (VERIFIED):
- **Prefill key FIFO** per prefill slot, owners only: `attns[L].prefill.sparse.indexer.keys`, bf16 TILE, column-sharded, entry j at slot `Cc + j` (`prefill_single.py:9-19`, `dsv41_model.py:1669-1670`). It is overwritten by the next prompt in that prefill slot; b16-1m has one prefill slot per mesh row (`DSV41_PREFILL_UP=1`).
- **Decode key slab** `M.m.index_owner[L].k_cache` for L in {2, 8, 14, 20}, **bfp8** (`dsv41_model.py:704-750`). Layers 24/28/32/36 alias layer 20's slab (:745). b16-1m sets `DSV41_IDX_KEY_SHARD=1`, so every 1M-context slab is **column-sharded**: entry e on mesh column e % 8 at local row e // 8, per device [U, 1, n_local, 128] (`indexer.py:233-245, :323-341, :459-474`). Positions up to 32768 also have a replicated head slab, which we do not need.
- The FIFO -> slab hand-off is **lazy**: recorded per user and flushed at the first decode or verify step, or on slot eviction (`dsv41_model.py:1677-1735`). `release_user` **drops** the pending record (`:1177-1183`). A request that finishes at prefill (max_tokens = 1) therefore never fills its slab, so `extract.user_state` calls `flush_key_exports([p])` first.

**Compressor partial state.** `attns[L].prev_cs` [1, 1, U, 1024] fp32 per ratio-2 owner: the [kv | score] projection of the last prompt token (`prefill_handoff.py:226-252`, `dsv41_model.py:687-692`). **Not needed:** E is even, and the ring replays [E, n).

---

## 2. Per contract group: source, transform, destination

E is the hand-off boundary, a multiple of 128. `repack.handoff_end` defaults to tt-d-gen's rule (n - 1) // 128 * 128 (see C3). `win_lo = n - 256` is the oldest position `extract` reads.

| Contract (ours) | Their source tensor / location | Transform | Ours (`repack` output) | Tag |
|---|---|---|---|---|
| `swa_window` L0, L1: bfp8 TILE [256, 512], ring rows (E-128..E-1) % 256 (`OURS tt/v41/kv_export.py:8-13, :270-273`) | pool ring rows `ring_origin + (L*U + u)*R + p % R`, p in [E-128, E), mesh row p//U, read on device r*8 (column 0) | gather fp8 -> bf16 (exact) -> **re-ring from R = 288 to 256**: row (p % 256); other 128 rows zero -> bfp8 on upload (the same cast our prefill does, `kv_export.py:288-290`) | `swa` [2, 1, 256, 512]; `carry` [40, 128, 512] for `fill_cache_for_user_` at row0 = (E-128) % 256 | VERIFIED |
| `csa_unified` rows [0, 256), layers 2..39 (window) | same ring formula, layers 2..39 (ring slots 2..39) | fp8 -> bf16, re-ring | `win` [38, 1, 256, 512]. With `decoder=False`: [19, ...], layers 21..39 come from `zero`, and the ring must replay at least 2541 tokens | VERIFIED |
| `csa_unified` rows 256 + w, sources 2/8/14 (ratio 2), w < E/2. Consumers 3-7, 9-13, 15-19 point at their source through the table (`kv_export.py:528-556`) | pool page rows of src s: `pt[w // 64]*320 + {0,64,128}[s] + w % 64` | fp8 -> bf16, no other transform: post-norm and RoPE'd on 448..511 at 2w on both sides | `ent2` [3, 1, E/2, 512] (order 2, 8, 14) | VERIFIED |
| `csa_unified` rows 256 + w, source 20 (ratio 1), w < E. Layers 21..39 point here | `pt[w // 128]*320 + 192 + w % 128` | fp8 -> bf16 | `ent1` [1, 1, E, 512] | VERIFIED |
| `index_k` owners 2/8/14, w < E/2 | decode slab `index_owner[s].k_cache` after `flush_key_exports([p])`; column-sharded: device r*8 + (w % 8), `[u, 0, w // 8]` | bfp8 -> bf16 (exact); no RoPE change. **fp4-simulated on their side** | `idx2` [3, 1, E/2, 128] -> bfp8 on upload (exact for fp4-grid values, INFERRED from the bfp8 format) | VERIFIED (layout) |
| `index_k` owner 20 (and Reindex 24/28/32/36 -> 20's rows) | same, layer 20 slab | same | `idx1` [1, 1, E, 128] | VERIFIED |
| CP2 split (`V41_EXPORT_CP2=1`, DS41F-0138) | n/a | window ring row r -> chip (r//8) % 2, local (r//16)*8 + r%8; entries 8-row blocks; keys in `8 x V41_EXPORT_IDX_SHARD`-row blocks at c*S2 + local (`kv_export.py:59-99, :307-317, :338-378`) | `export_layout(cp2=True)`. Or upload the natural-order `carry` / `ent*` / `idx*` and let `_write_window` / `_write_entry_rows` split on device | VERIFIED (by test) |
| replay tokens [E, n) | `M.book.context(p)` (`vllm_state.py:268-293`) | none | `replay_tokens` | VERIFIED |

The CPU test checks this mapping end to end. It builds their layout (`PageAllocator` / `PageLayout` loaded from their `kv_paged.py`; ring ids from `prefill_handoff.py:85-86`; slab interleave from `indexer.py:466`), then `user_state` -> `repack` -> `export_layout`, and reads back through our **real** `kv_export.table_rows`. Cases: one call and multi-call prompts, column-sharded and replicated slabs, plain and CP2 layouts, and n % 128 == 0. A mutation check confirmed the test fails when the ring modulus, the slab de-interleave or the CP2 granularity is wrong.

---

## 3. Semantics side by side (all three implementations)

| Quantity | Reference (`REF`) | Theirs | Ours (prefill export / ring) |
|---|---|---|---|
| window row | `kv_norm(wkv(x))`, RoPE last 64, fp8 **act_quant block 32** (ue8m0) (`REF:701-708`) | same, RoPE last 64; **fp8_e4m3 per element, no scale** (pool storage) | same, RoPE last 64; bf16 (csa) / bfp8 (swa); no fp8 simulation |
| RoPE family | window-only layers: theta 10000, no YaRN; compressed layers: theta 160000, YaRN x16 on 65536, unit magnitude (`REF:369-389, :680-697`) | the reference's own `precompute_freqs_cis` (`loader.py:32-39`) | HF V4 rotary with `attention_factor = 1.0` forced (`OURS reference/deepseek_v4/configuration_deepseek_v4.py:297-320`) |
| pair layout | adjacent pairs (2i, 2i+1), `view_as_complex` (`REF:392-406`) | adjacent pairs, pair-swap matrix P (`attention.py:55-73`) | adjacent pairs: `rotary_embedding_llama` + trans_mat with `repeat_interleave(2)` tables (`heavily_compressed_attention.py:208-210`, `v41/attention.py:9-12`) |
| compressed latent | pooled, norm, RoPE at j*r, **fp4 block 16, e4m3 scale** (`REF:755-761`) | pooled, norm, RoPE at j*r; fp8_e4m3 storage; no fp4 simulation | pooled, norm, RoPE at j*r; bf16; no fp4 simulation |
| index key | `k_norm(wk(latent_pre_rope))`, RoPE last 64 at j*r, fp4 block 32 e8m0 (`REF:537-547`) | same, fp4-simulated; bf16 FIFO / bfp8 slab | same; **no fp4** (prefill default) / ring: no fp4; bfp8 |

---

## 4. Mismatches, ranked by how likely each is to break decode

| # | Mismatch | Effect if ignored | Handled? |
|---|---|---|---|
| **M1** | Ring modulus: theirs is p % **288** (spec build) or p % **128** (plain build); ours is p % **256** with exactly the last 128 at (E-128) % 256 | Wrong or garbage window rows, so wrong decode. With **R = 128** the ring holds only [n-128, n), and E < n needs [E-128, E): **unservable** unless n % 128 == 0 and E = n | `repack` re-rings, and refuses when E - 128 < `win_lo`. b16-1m has R = 288 (INFERRED; check the build log line). For a plain build, set `DSV41_RING_ROWS=288` |
| **M2** | A prefix-cache hit (host tier `DSV41_APC=1` or device `DSV41_APC_PAGED=1`, both on in b16-1m) recomputes only [s, n) with s <= n - 128 (`prefix_cache.py:16-17, :963`). The ring rows below s are **stale** (an older request's rows), yet we need down to E-128 >= n-256 | **Silent** wrong window rows when s > E - 128 | `install_capture` logs computed pieces, including host-tier restores; `repack` raises when [E-128, E) is not covered. **Send hand-off requests without a prefix hit** (unique prefix). Without the capture log, coverage is UNVERIFIED (noted in `packed["notes"]`) |
| **M3** | KV precision: their window rows and latents are **fp8_e4m3** without scales (about 3 mantissa bits; \|x\| < 2^-9 becomes 0; saturates at 448), and their prefill itself reads the fp8 pool (P2a). Ours are bf16 | Lower accuracy, not a format break. Their note: fp8 read-mode prefill costs **logits PCC 0.93-0.96 at 32k / 40 layers** (`common.py:49-50`, their measurement, not ours) | Not fixable on our side. Measure GSM8K or PCC of ring decode after the hand-off against our own prefill |
| **M4** | Reading window rows or pages **after** `release_request`: pages are freed and the user re-admitted with one page (often its old page 0). Decode steps for other users then feed the released user token 0 **at position 0**, which overwrites ring slot 0, entry 0 of source 20, and key slab entry 0 (`dsv41_model.py:1177-1183`, `vllm_state.py:389-413`). The pending key export is dropped | Wrong or corrupt rows | `install_capture` reads inside `release_request`, before the original runs. `user_state` asserts the user is live |
| **M5** | Lazy key export: the decode slab is empty for a finished prefill until a decode step runs, or forever with max_tokens = 1 | All-zero or stale index keys, so wrong top-512 | `user_state` calls `flush_key_exports([p])` (their own path) before reading the slab |
| **M6** | Index keys are fp4-simulated on their side, not on ours | Small score changes; their keys match the reference more closely | Accepted; noted |
| **M7** | Column-sharded decode key slab (`DSV41_IDX_KEY_SHARD=1`): entry e is on column e % 8 | Permuted keys if read from one chip | `cs_deinterleave`, tested |
| **M8** | Hand-off boundary rule: you specified E = n // 128 * 128; tt-d-gen with `pd_migrate_tail = 0` uses (n - 1) // 128 * 128 (`tt-d-gen .../engine/include/engine/control/prefix_indexer.hpp:75-91`, `types.hpp:308-316`). They differ only when n % 128 == 0 | With E = n the ring replays 0 tokens and cannot produce the first token itself; their prefill sampled it, but our engine does not use that | `handoff_end(rule="ttdgen")` is the default; `rule="floor"` is available |
| **M9** | Decoder windows: their state has all 40 windows, so we can ship `win` [38, ...] (the `V41_PREFILL_DECODER=1` table, ring replays < 128 tokens) | If the ring / tt-d-gen pair is configured for the encoder-only contract (`pd_migrate_tail=2541`, `n_win=19`), the decoder windows are zero and the ring replays at least 2541 tokens | `repack(decoder=True)` is the default. The table side must be the decoder variant (`exp.decoder`, `kv_export.py:537, :549`) |
| **M10** | CP2 index-key granularity: our export uses `8 x V41_EXPORT_IDX_SHARD` (default 512); the ring uses `8 x DSV41_INDEXER_SHARD_ROWS` (harness default 1024) (`kv_migration.py:122-126`) | Keys permuted in 512 / 1024 blocks | `export_layout(idx_gran=...)`. Must match the ring's recipe (this is a launcher concern, not specific to the port) |

---

## 5. vLLM request -> model user -> pages (for locating a request)

- The plugin speaks **logical state slots** (`prefill_forward(empty_slots)`, decode row i, `release_request(slot)`). `M.slots.phys[slot]` gives the **model user p** (`vllm_state.py:93-265`). The map is permuted by `claim_rowaware` / `claim_balanced` / `bind` / `dodge` (b16-1m: `DSV41_PREFILL_ROW_AWARE=1`) and by decode-bucket compaction, which re-prefills the user into another p (`generator_vllm.py:1998-2042`). VERIFIED.
- The request id reaches the model only with the device prefix cache: `rid_map` / `apc_paged.set_info(p, ..., rid)` (`generator_vllm.py:1637-1641, :1724-1725`). The robust key is the **token prefix**: `M.book.context(p)` = prompt plus fed tokens, cleared at release (`generator_vllm.py:803`, `vllm_state.py:268-293`). `extract.find_user(M, prompt_ids)` uses it.
- Pages: `M.m.pool.allocs[p // U].pages[p]` or `M.m.pool.table_host()[p]`. After `release_request` the list is gone (M4).

## 6. How to run it in their server (`extract.py`)

1. Control port (`ssx.py`), server idle: `import sys; sys.path.insert(0, "<this dir in the container>"); import extract as X; X.install_capture(M)`.
2. Send each hand-off prompt with `max_tokens=1` and a prefix no earlier request shares (M2). With max_tokens = 1 the request is released right after its prefill and captured inside `release_request`.
3. `X.CAPTURED[(p, n, hash)]` holds the state dict. `X.save_state(st, path)` writes it; on our side run `repack.repack(torch.load(path))` and then `export_layout` or a device upload.
4. Cost (INFERRED): about 2.5 * n gathered pool rows (16384 rows and 16 MiB per gather) plus 8 whole per-device slab reads per owner layer (about 270 MB of host floats each at 1M for layer 20). At 1M tokens that is several GB of host memory and probably tens of seconds on the engine thread. Use small prompts first.

## 7. Corrections to the brief

- C1: the ring slot is `position % pool.ring_rows`, which is 288 on the spec build, not % 128 (M1).
- C2: "index keys unrotated" in our contract means no Hadamard. Both sides RoPE the keys (section 0).
- C3: our engine's boundary rule is (n - 1) // 128 * 128 (M8).

## 8. Not verified / open

- Nothing was run on their server. The live readers (`LiveReader`, `flush_key_exports`, `gather_pool_rows`, `to_torch` of bfp8 slabs) are untested. The index math under them is tested on the CPU.
- R = 288 on the running b16-1m server: INFERRED from env and code; confirm from the server log (`dsv41_model.py:223`).
- That the lens given to the sink in the interleaved path is the piece end is INFERRED (`dsv41_model.py:2633-2644`). Coverage holds either way (`test_end_to_end_contract` multi-piece cases).
- Decode accuracy of our ring on fp8-rounded, fp4-key state: UNMEASURED. First device step: one prompt, hand-off vs our own prefill, compare ring logits (PCC) for the first 32 decode tokens.
- Out of the three-group contract: our ring's DSpark drafter window and Engram history come from the replay and token ids, as with our own prefill. INFERRED unchanged.
