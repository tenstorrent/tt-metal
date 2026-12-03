# VF.1: why test_cache_starts fails on galaxy_8x4-full (read-only diagnosis, 2026-12-02)

## Verdict
**The TEST is stale. The model is not at fault.** The test was written for the per-position 0_window_kv cache
(WINDOW_KV_KEEP=full). The default became `snapshot128` on 2026-11-07 (P.42, commit 09295c85752, an
owner-authorized contract change). P.42 updated test_adapter_acks, test_kv_layout and test_runner_contract, but
not test_cache_starts / parts.py. Their last change is bf51b39cf34 (2026-10-27), before P.42. The test has not run
since P.42: every seed run was a C.* component task in October, and DG.1 listed it as NOT RUN. So VF.1 is the first
time it has met the snapshot layout. The 8x4 box and the 5120/10240 numbers are not the cause. DG.1 is not the
cause either.

## 1. What is served vs what the test assumes
- Served (tt/settings.py:1334-1366, WINDOW_KV_KEEP default "snapshot128"):
  - The model keeps a 192-row ring for each slot and layer, for its own attention: position p at ring row p mod 192
    (tt/attention.py:820-836).
  - It serves a 128-row snapshot: position p at row p % 128, for p in [cap-128, cap), cap = end//64*64.
  - It does not keep per-position window rows for [0, end) anywhere.
  - serving_contract.md:70 and :83-103 say the same.
- What state.served(layer, length)["0_window_kv"] returns:
  - tt/model.py:501-503 calls TtWindowCache.to_host(length).
  - When there is a ring, that returns `_ring_natural(0, ceil32(length))` (tt/attention.py:1572-1577): the ring's
    rows in natural order, **zeros at every position the ring no longer holds**.
  - It does not return the served snapshot. That one comes from `snapshot_host()`, attention.py:1428.
- What the test assumes:
  - parts.check_turn (parts.py:154-176) and test_cache_starts.py:65-83 treat window_kv as a linear [0, end) cache.
    They check three things:
    - rows [0, start) stay bit-identical across turns;
    - rows [start, end) match the golden;
    - after a pulled-back chunk, rows [start, lo) are unchanged, and layer 0's rows [lo, prev_hi) are rewritten
      with the same bytes.
  - caches.served_configs marks window_kv `snapshot=True` (caches.py:176-177). The test never looks at that flag.
- The scenario numbers are fine on this box:
  - server_rules.SCENARIOS (server_rules.py:260-265) is written in terms of CHUNK / MAX_SEQ / H.
  - At 5120/10240 the plans make sense: cold (0,5120)(5120,6089); follow-ups at 2496 / 2848; pulled back
    (2496,7616)(5120,10144).
  - The pulled-back start 5120 = MAX_SEQ - CHUNK, which is exactly the start the model's `pin` carry covers
    (attention.py:828-831).

## 2. "Rows of [0,5120) changed by the next chunk" is expected by design
Every failure matches the ring's behaviour exactly:
- **Layer 0 PCC about 0.17 over [0,6089) (0.26 over [0,2536)).** Only the ring's last 192 positions are non-zero.
  The rest are zeros compared against real golden rows.
- **Layers without dumps, "last-window ... pcc None".** The golden's ring-snapshot positions fall where the
  device's ring is now zero. Zero variance gives PCC None.
- **"rows of [0,5120) changed by (5120,6089)".** After chunk 1 the ring held [4928,5120). Chunk 2 wraps the ring,
  so to_host now shows zeros there.
- **pulled_back: "128 rows below actual_start 2496 changed (first rows 2368..)".** The ring held [2344,2536) after
  turn 0. Positions [2368,2496) were evicted.
- **"pulled-back chunk rewrote 192 rows of [5120,7616)".** Exactly the ring size: [7424,7616) was evicted by the
  chunk ending at 10144.

No row of a position the cache is supposed to hold is shown to be wrong. The compressed-KV and index-K configs
(per-position caches) produced **no** failures in any of the 4 cases, at every KV source.

Other evidence that the served window KV is correct:
- test_runner_contract.py:37-40 already documents that the per-position byte rules "apply to per-position caches
  only" under snapshot128.
- test_determinism.py:92 already leaves 0_window_kv out of state.served.
- test_adapter_acks and test_runner_contract check the snapshot through caches.snapshot_failures
  (caches.py:817-832) and passed on earlier galaxy gates.
- test_runner_dsv4disag (DG.1 report §2) passed today, with window KV drift / last-window checked through the
  exported table.

## 3. DG.1's caches.py change
DG.1 (5d11f9c5f5c) added BFP4 record support for the compressed configs only:
- the BFP4_* constants and compress_kv_bfp4 / bfp4_decode;
- `c["bfp4"]` when `kind == "compress"`;
- decode / layout_failures branches.

Nothing on the window path changed: served_configs' window entry, rows_of, golden_failures, select. **It did not
alter this comparison.** The compressed configs pass, so the bfp4 path works here.

## 4. Honest fix (owner approval needed: test_cache_starts.py and parts.py are frozen contract tests)
Bring test_cache_starts in line with P.42 the way test_adapter_acks / test_runner_contract already are. For a
`cfg.get("snapshot")` window config:
1. Drop the per-position window rules:
   - rows [0, start) bit-identical (check_turn);
   - the pulled-back "rows [start, lo) unchanged" check;
   - layer 0's "rewrite with the same bytes" check.
   Log them as n/a under snapshot128, as test_runner_contract.py:361 does.
2. After each turn, compare the served snapshot itself:
   - assemble the 128 rows from the cache's `snapshot_host()` (chip 0, and every chip should be equal), either via
     a state accessor or by extending state.served;
   - check them with `C.snapshot_failures(kvc, gk, cfg, ..., C.snapshot_cap(end), thr, ...)`.
3. Optional, to keep the test's start-coverage value for attention: compare the ring-held rows, the last
   min(192, end-start) positions of to_host(end), against the golden.
4. Keep every compressed-KV / index-K rule as it is. Those caches are per-position.

serving_contract.md:61 still describes test_cache_starts with the seed starts (0, 960, 1312, 2048). Update its
"Tests" line along with the test.

## Other tests with the same assumption
- **test_kv_layout.py, test_adapter_acks.py: already snapshot-aware since P.42.** test_kv_layout.py:34;
  test_adapter_acks.py:34-46 and :99-103 / :176-180 / :202. They should not hit this.
  - Neither ran in VF.1: the && chain stopped at test_cache_starts.
- **test_runner_smoke.py: worth checking before it runs.** It calls state.load_served(layer, {0_window_kv:
  migrated rows}, cap) (test_runner_smoke.py:16, :174), which loads per-position window rows
  (tt/model.py:508 → window.load_host).
  - Not verified here.
- **Sibling model: xing40_a4b_d_p/tests/bringup/contract test_cache_starts.py and test_pulled_back_chunk.py also use
  parts.check_turn.** Only relevant if that model ever adopts a snapshot window.
