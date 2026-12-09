# QWEN4_PAGED_IDX: frozen interface (slice 1)

Owner: agent C (IDX). Base: idx-w2 + P3h + w3-prep (branch `ssinghal/qwen4-35B-idx-wire`). Names below are frozen; changing one needs a message to B and A.

## Ownership
| slice | owner | files |
|---|---|---|
| 1 interface + decode hooks, 2 decode rungs / trace / mutants, integration (merge A's and B's commits, flag-off identity golden), 4 audit brief / silicon smoke design / frozen export | C | `ttnn/paged_idx.py`, `qsa_stock.py`, `host_feed.py`, `layer.py` (pass-through), `model.py` / `model_build.py` / `mtp_v2.py` (wiring) |
| 3a ALL prefill: `index_state`, `_write_blocks`, `score`, `topk` (non-rows path), `_rows_index` score + top-k (rows path), `chunk_violation` `p0 % 128` clause under the flag | B (P4); `QsaPrefill.pidx` is already in slice 1a |
| 3b `contract.snapshot` index keys through the table, hit restore by page id, `dram_budget.py`, budget tests | A |

## Flag, where parsed
`QWEN4_PAGED_IDX=1` (default 0), `paged_idx.enabled()`; read once in `ModelOptions.__post_init__` after `paged` (`o.pidx = PagedIdx(o.paged)`), refusals in `paged_idx.check_options(o)` (ValueError at option time): needs `QWEN4_PAGED_KV=1`, `QWEN4_QSA_FAST=1`, MTP k = 1, no TAILFUSE / ONE_INDEX. `QWEN4_PAGED_IDX_V2` (S1.v2) is refused until its audit lands. Flag off: `o.pidx is None`, `chain.pidx is None`, every hook is `if chain.pidx is None:` around the unchanged code (golden proves it).

## What is allocated, by whom
* Pool: per QSA layer (11 = 10 trunk + draft), per chip: `idx_pool [pages,1,32,128]` bf16 TILE zero filled, 8,192 B per page per layer, `pages = PagedKV.n_pages`. Allocated by the chain at build through `PagedIdx.alloc_pool(dev)` (before any capture). It REPLACES the static slab: with the flag on `chain.idx` IS the pool and `chain.idx_flat` is None.
* Page id == KV page id. No index allocator, no free list: `PairPool` / `SharedPairPool` reserve / release / refcounts own the page. A shared prefix page shares its index page by id; a hit copies no index slab; a hit lane's writers start at `resume / 128` (resume is a multiple of 128) so a shared page is never written.
* S1 table (decode): `IdxTable`, uint32 RM `[1,1,32,table_width]` per DEVICE (pairs as `BlockMapTable`), row `k` = page row of pool lane k's user `k // rpu` (S1 reads `table[row0 + lane]`, row0 = 0 on the canonical-rows chain), rest scratch. Rewritten in place by `PagedIdx.refresh()` when `PagedKV.version` moved: called in `MtpV2Model._paged_round_start` next to `pg.table.refresh()`, never inside a trace.
* Budget helpers (A): `paged_idx.page_bytes()` = 90,112 B (11 layers), `pool_bytes(pages)`, `stage_bytes(block_rows)` (prefill staging slab, one lane / layer at a time), `table_bytes(block_rows)`, `s1_width`, `table_width`; plus the shared S1 score buffer (`lanes * s1_width * 2` B per device, see the limitation below). The static slab term of `dram_budget.usage` is 0 with the flag on.

## Bind points
* Decode chain: `QsaChipStock(..., pidx=)` -> `chain.pidx`; `QsaShard(..., pidx=)` and `model_build` pass `opts.pidx`; `MtpV2Model._wire_paged` builds `IdxTable` after `BlockMapTable` and calls `pidx.attach(chain)` for the 11 chains before `freeze()`.
* Prefill: `QsaPrefill.pidx` is a read-only property = `getattr(self.chain, "pidx", None)` (landed in slice 1). Non-None: `ch.idx` is the pool, `ch.idx_flat` None.

## Host API (numpy / torch only, no device; `PagedIdx(PagedKV)` works on a bare host `PagedKV`)
* `lane_pages(pair, user) -> int64 []` mapped page ids in logical order; `page_row(pair, user, n=None) -> int64 [n]` padded with scratch.
* `chunk_pages(owner_pair, user, p0, n_blocks, device_pair=None) -> int32 [ceil(nb/32)]`: p0 a multiple of 128 (ValueError otherwise; P4 starts are multiples of 1024), owner pair's pages; `device_pair != owner_pair` -> all scratch (page 0). `chunk_tables(owner_pair, user, p0, n_blocks, device_pairs) -> [torch int32 [1, n]]` one per device: the `page_table` of `ttnn.experimental.paged_fill_cache(ch.idx, blk, page_table, batch_idx=0)`; upload per device with `PerDevice.upload`.
* `stage_tables(owner_pair, user, kv_blocks, device_pairs) -> [torch uint32 [1,1,1,N]]` N multiple of 16: the table of `qsa_q4.idx_page_gather(ch.idx, table, out)`; other-pair devices all scratch.
* `read_keys(pool_host, pair, user, n_blocks) -> float32 [n_blocks, 128]` logical order through the lane's page row (the `contract.snapshot` `qsa_index_keys[li]@d` item; same key / shape as the static read); `host_pools()` fresh numpy `idx_pool.IdxPool` per layer (the FAKE POOL for host tests: `idx_pool.write_decode / write_prefill / gather_stage / score_paged` model the kernels; `idx_pool.stage_table / check_table_rows` pin A-2).
* Fake for host tests: `pk = PagedKV(h, pool_users, ctx, pool_cls=...)`, `px = PagedIdx(pk)`; see `tests/test_paged_idx_host.py` (also a P3h `SharedPairPool` hit).

## Seam functions (the only top-k / score entry points)
* `paged_idx.topk(sc, k, *, valid_length=None, tier=None)`: THE top-k of the model (decode, cold prefill, hit restore). `sc` = the score tensor as the stock op takes it (bf16 RM; decode `[1,1,32,W]`, W = `s1_width`; prefill / rows `[1,1,Sq,block_rows]`); returns uint32 RM ids; `valid_length` (int, prefill) forwarded only when given. `tier` None / "stock" = `topk_large_indices`; any other value ValueError until TK2 (D's flag) lands. B's `_rows_index` replaces its `topk_large_indices(sc, k=topk, valid_length=kvl)` call by this call, nothing else changes.
* Prefill score through the pool (cold prefill, rows path, hit restore: the SAME three calls, per chunk lane row, chunk starts any multiple of 128):
  1. `tabs = pidx.stage_tables(owner_pair, user, kvl_blocks, device_pairs)`; upload (`pd.upload(tabs, ttnn.uint32, RM)`).
  2. `stage = ttnn.zeros([1,1,W,128], bf16, TILE)`, `W = ceil(kvl_blocks / 32) * 32`; `qsa_q4.idx_page_gather(ch.idx, tab_dev, stage)`.
  3. `sc = indexer_score_dsa(iq, stage, gate, chunk_start_idx=..., kv_len=kvl, cache_batch_idx=None, ...)` (the static call minus `ch.idx` / `cache_batch_idx=user`); free `stage`.
  `index_state` / `_write_blocks` write with `paged_fill_cache` and `chunk_tables`; the last page's rows past `nb` are zero padded. [?] `indexer_score_dsa` over a `[1,1,W,128]` stage with `cache_batch_idx=None` and `paged_fill_cache` partial-page rounding are exercised by rungs `s_idx_pf_parity` / `h_idx_chunk_write` before any silicon.
* Decode (C only; for A's cells): `index_tail4(tile_ids=it_tile)` writes, `index_score_paged` (S1 v1) scores, in LOGICAL column order, so `_remap_ids` / `selection_row` are unchanged. New host feeds through `host_feed.LaneTables`: `it_tile` (exists), `valid_rows` uint32 `[lanes,1]` (complete blocks per lane row, 0 for a dead lane), `bound` uint32 `[1,1]`. With the STOCK top-k the scorer runs WITHOUT `bound` (whole row; the columns past `valid_rows` are overwritten with NEG): a bounded row leaves stale columns that a stock top-k over the full width would pick. `bound` is fed, and used only under a top-k mode that never reads past it (TK2).

## Stated limitation: decode with the stock top-k is correct, not the fast path
`index_score_paged` has a live `bound` (columns in use this step): only the first ceil(bound / 256) chunks of every lane row are read and written, the columns beyond stay STALE. The stock `topk_large_indices` ranges over the whole row, so a bounded scorer would let stale columns (finite scores of an earlier, longer lane) displace real ones; with the stock top-k the chain therefore runs S1 UNBOUNDED (every column >= `valid_rows` is overwritten with NEG; unmapped pages read the scratch page). Result: the paged decode is correct and prefix pages share by id, but it streams the whole lane row per step, so the deep-context decode numbers of P5.2 need the bounded scorer AND a top-k that never reads past the bound: S1.v2 (`QWEN4_PAGED_IDX_V2`, refused until audited) + TK2 (`paged_idx.topk(..., tier=)`). Both seams exist; neither is wired. The `bound` feed is already produced (`host_feed.LaneTables`, name `bound`) and unused.
Costs of the unbounded stock path on top of the scorer: one `ttnn.pad` per layer (`[lanes,1,1,W]` -> `[1,1,32,W]`, the stock top-k input) and the shared S1 score buffer `[lanes,1,1,s1_width]` bf16 (one per device, `PagedIdx.score_buf`: lanes x s1_width x 2 B, 8.4 MB at 1M and 16 lanes).

## Rung names (host `h_`, ttsim `s_`) for A's LANE_MODE=cross cells and the audit brief
`h_idx_off_identity`, `h_idx_table_rows`, `h_idx_snapshot_table`, `h_idx_chunk_write`, `s_idx_dec_parity`, `s_idx_dec_trace`, `s_idx_pf_parity`, `s_idx_hit_eq` (cold prefill vs hit restore, same top-k tier), `s_idx_cross_lane` (`QWEN4_PAGED_KV_SHUFFLE` seeds: the pairs hold different permutations). Final gates in the audit brief (slice 4).
