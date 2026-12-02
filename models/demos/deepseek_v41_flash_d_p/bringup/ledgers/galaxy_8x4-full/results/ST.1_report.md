# ST.1: the bounded-replay path is stateless (test only)

OWNER 2026-12-02: a permanent stateless gate test for the bounded-replay path, packed and single, plus the replay
path's accuracy against the reference limits. No model code changed, no default changed (stateless is not the
default; the steady path still reads the slot's carries). Test: `tests/test_stateless.py` (BATCH_SHARED, one model
load, through the resident runner). Box: galaxy_8x4, 40 layers, chunk 8192, DECODER_SKIP=decode (the served mode).

## 1. Per-slot state inventory (host and device)

What a slot keeps between chunks besides the served caches (the engine's slabs: compressed KV, index keys, window
snapshot). "Replay reads it?" is what this test measured: none of them changes a replay chunk's result.

| # | State | Where | Code | Steady path reads it | Replay path reads it |
|---|---|---|---|---|---|
| A | rtail: the region carry blocks of chip 0 + `rtail_end` | device [1,1,carry,page] + host | `tt/attention.py` TtWindowCache.rtail (WINDOW_KV_FORMAT=bfp8_tiles / region) | yes | no (scrambled: 0 diff) |
| B | window ring: the last 192 rows a layer + bookkeeping `pos`, `vend`, `own`, `end`, `writer` | device WindowRing.t + host | TtWindowCache.ring (`tt/attention.py:696`) | yes (carry [start-128, start)) | no |
| C | pin: the pulled-back last chunk's carry + `pin_at` | device WindowRing + host | TtWindowCache.pin | yes (start = max_seq - chunk) | no |
| D | ring / window bookkeeping: `history`, `origin`, `cut`, `missing`, `snap_cap`, `snap_missing`, `_pending` | host | TtWindowCache, `TtDS41Model._window_policy` | yes (carry_ready / refusal / truncation) | no (replay truncates every window at start) |
| D' | GLUE / CKV tail buffers `_tail`, `_tail_blocks`, `_tail_buf` | device | TtWindowCache (GLUE_FOLD / CKV_PACK_BEFORE_GATHER) | when on | no (scrambled: 0 diff) |
| E | engram tails (the compressed ids of the 3 positions before the chunk) and the slot's id history `history`, `tokens`, `engram_where` | host | DS41DeviceState.tail / note_tokens (`tt/model.py:360`) | yes | YES: the tail is computed from `history[start-3, start)`; the adapter has no header field for it (see finding F1) |
| E' | device id history `ids_dev` (ENGRAM_DEVICE=on only, off by default) | device | DS41DeviceState.device_engram | when on | not exercised (default off) |
| F | top-k / candidate stores of the latest chunk `topk`, `cands` | device | DS41DeviceState.put | no (same-chunk readers) | no |
| G | ChunkMemo `memo` (INDEXER_GLUE) | host + device | DS41DeviceState.memo | no (cleared per chunk) | no |
| H | `deep_in`, `tail_state` (DEEP_LAYERS=tail / replay128 only) | device | DS41DeviceState | not served (adapter asserts) | n/a |
| I | per-slot attention table `table` (STATIC_TABLES=on only, off by default) and private k8 index-key copy `k8` (INDEX_K_SOURCE=private only, served by default) | device | `tt/compressor.py` TtServedRows | when on (DS41-294) | not exercised (defaults off) |
| J | `SNAPSHOT_ENDS`, `WINDOW_UNWRITTEN` (keyed by slot) | host | `tt/runners/kv_contract.py:244` | in-process read-back only | no (not on the compute path) |
| K | model-level shared buffers (not per slot): index-key decode buffers (epoch-guarded, P.76), history-gather buffers (prefetch markers cleared per chunk, FIX.39), packed constant caches (`packed_glued._gconst`) | device | `tt/index_keys.py`, `tt/history_gather.py`, `tt/packed_glued.py` | keyed / epoch-guarded | no |

## 2. Identity: replay path with the slot's state intact vs overwritten / wiped

A request R runs 3 chunks on the replay path in the same slot(s): chunk 0 = [0, L); chunk k = [P_k - 128, P_k - 128 + L)
with global_write_start P_k, the engram tail ids (3 ids before the start) given to the slot before each chunk
(`note_tokens(ids[s-3, s), s-3, s)`, what tt-d-gen's prefill_token_window will carry). Worlds:

- intact: nothing between R's chunks.
- other: before each continuing chunk another request Q runs in R's slot (same state object): Q shares R's prefix
  [0, P_k) (a prefix-cache hit), own text after, R's next boundaries: overwrites every carry above (A, B, C, D, D', E's
  tails and history at [P_k - 128, P_k+1), F, G, the served snapshots and the served rows >= P_k).
- wiped: as other, then the slot's DS41DeviceState freed and dropped (rebuilt by the runtime: every host carry empty),
  and every device carry of the new state (each layer's ring, pin, rtail, tail buffer) overwritten with random bytes.

Compared: every computed layer's output (raw bytes of each request's rows, layers 0-19) and every served record of
the slot over [0, cap(end)) after each chunk (compressed KV and index keys of every KV source incl. layer 20, the
encoder layers' window rows and served 128-row snapshot, the host engram tails); the decoder layers' windows are never
written or served under decode (DS41-240, DS41-366) and are not compared.

| Case | Chunks (start, end, gws) | other: mismatch / compared | wiped: mismatch / compared | carry tensors scrambled |
|---|---|---|---|---|
| lanes8x1k (8 x 1024, packed glued) | (0,1024), (896,1920,1024), (1792,2816,1920) | 0 / 1680 | 0 / 1680 | 1920 |
| lanes4x2k (4 x 2048, packed glued) | (0,2048), (1920,3968,2048), (3840,5888,3968) | 0 / 840 | 0 / 840 | 960 |
| single 8192 (prefill_chunk) | (0,8192), (8064,16256,8192), (16128,24320,16256) | 0 / 210 | 0 / 210 | 240 |

Result: on the replay path no output and no served record depends on any per-slot carry (A-D', F, G): the replay path
is stateless given the served caches and the engram tail ids. Run: resident request 20261202-110922-443cf8 (rc 0,
907 s including the bench's warm-up).

The gate run (section 5) repeated every number above exactly.

Negative controls (recorded as stateless_control_*, not gated): the same comparison (1) without the engram tail ids in
the wiped world, and (2) on the steady carry path (chunks [kL, (k+1)L), no global_write_start) with another request in
the slot between, must show differences, otherwise the identity above would be no evidence. They do:

| Case | control: no tail ids (wiped) | control: steady path, other request between |
|---|---|---|
| lanes8x1k | 976 of 1680 differ, first: chunk 1 layer 1 (the first engram layer) | 992 of 1680 differ, first: chunk 1 layer 0 (the window carry) |
| single 8192 | 120 of 210 differ, first: chunk 1 layer 1 | 124 of 210 differ, first: chunk 1 layer 0 |

## 3. Replay-path accuracy (8192, every layer)

Golden state at 51200 loaded (its id history too), one replay chunk [51072, 59264) (51200 - 128, 8192 rows) with
global_write_start 51200, actual_end 56320; every window truncated at 51072; the decoder run too (DECODER_SKIP=decode
with `last` not given; serving never runs it in prefill: this measures the path at the output). Rows [51200, 56320)
vs golden chunk_10, the limits of test_chunk8192_reference `last` (drift-last.json). Resident request
20261202-112526-2afd1e.

| Metric | replay | limit | steady (test_chunk8192_reference last, QB.1 / PB.MB) |
|---|---|---|---|
| err_final_hidden | 0.1554 | 0.2422 | 0.1345 |
| pcc_final_hidden | 0.98785 | - | - |
| top5_overlap | 1.000 | 0.9943 | 1.000 |
| top1_match | 1.000 | - | - |
| err_layer_L19 | 0.1452 | 0.2643 | - |
| err_layer_L39 | 0.7965 | 1.5332 | 0.6625 |
| worst err_layer / limit | 0.63 (L07) | - | - |

All 40 layers and the final hidden within their limits (replay_accuracy_fails 0). The replay costs +0.021 in final
hidden rel (0.134 -> 0.155, +15 %): the 128 replayed rows' windows are truncated at the replay start by design
(DS41-207 / DS41-221's mechanism, here bounded to the first 128 rows' windows plus their spread).

## 4. Findings (nothing fixed here)

- F1 (state E, engram tail): the replay chunk's engram tail is computed from the slot's host id history
  (`tt/model.py:360` DS41DeviceState.note_tokens: `history[start - 3 : start]`); the runtime
  (`tt/runners/adapter.py:_run` / `prefill_packed` -> begin_packed) has no input for the tail ids. Stateless serving
  needs the tail ids from the chunk header (tt-d-gen jazpur/dsv4-disag prefill_token_window; Jonathan Azpur's glue
  maps window ids -> prev_token_ids). This test feeds them through note_tokens; without them the outputs differ
  (control (1), and DS41-294's no_prefix_ids 220 max abs).
- F2: STATIC_TABLES=on (per-slot attention table) and INDEX_K_SOURCE=private (k8 copy) are per-slot state the replay
  path would read (DS41-294); both off in the shipped defaults, not exercised here.
- model_bringup single 5120 from a worktree: not run as a worktree (section 6).

## 5. Gate run (the final check, after the controls were added)

`gate ST.1 --check`: PASS (rc 0, 1429 s, one process with the framework's test_determinism: determinism_max_abs_diff
0.0). stateless_mismatch_{lanes8x1k,lanes4x2k,single}_{other,wiped} = 0; stateless_compared = 1680 / 840 / 210 each.
Replay accuracy repeated bit for bit (err_final_hidden_replay 0.15540, top5 1.0). Case walls: lanes8x1k 474 s (with
controls), lanes4x2k 218 s, single 299 s (with controls), accuracy 15 s a chunk (warm).

## 6. model_bringup single 5120

The brief asks for model_bringup's single 5120 from a worktree. Not run that way: a worktree process opens the mesh
fresh (the driver leak was 77.6 GiB unaccounted after this task's first run, over the overseer's ~75 GiB pause
threshold), and model_bringup's ttnn/ttnn/bringup differs from this branch in 147 files including the forks' C++
(a worktree needs its own build). Instead the same test's single case ran at chunk 5120 on this branch through the
resident runner (no device open): the batching branch's single-request path is a superset of model_bringup's
(test_cross_branch: 0 of 91 records differ at 5120 and 8192; DS41-417), and CV.1 (next) re-checks single-request bit
identity between the branches before they converge.

NOT RUN. A 5120 load is another model configuration, so the resident runner starts a new process (a fresh device open)
just like a worktree would; the gate's own process had already put the leak at 75.1 GB. Recommendation: CV.1, which
loads 5120 on both branches anyway, runs `tests/test_stateless.py::test_stateless` there (the file takes the chunk from
the spec; at chunk != 8192 it runs the single case only, max_seq 143360). On model_bringup it needs
tests/packed/isolation_common.py (Bench) and tt/packed.Segment, which that branch lacks: copy those two helpers or run it
after the convergence.
