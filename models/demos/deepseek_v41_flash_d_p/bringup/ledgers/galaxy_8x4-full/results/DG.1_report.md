# DG.1: Jonathan Azpur's tt-d-gen glue on the converged branch, tested against tt-d-gen jazpur/dsv4-disag

Owner 2026-12-02. tt-d-gen @ 05e48380113 (`/scratch/$USER/tt-d-gen-dsv4disag`, its own build venv312; read and run,
never edited). Box galaxy_8x4 (SP 8 x TP 4), FABRIC_2D. The spec's `serving.server_repo` is unchanged.

## 1. Port of origin/jazpur/dsv41-prefill-engram (4 commits)

| commit | what | how it landed |
|---|---|---|
| 69da1482194 | `COMPRESS_KV_SERVE=alias`: the compressed-KV reuse layers published as aliases of their source (migration_configs open point 8) | re-applied: `Setting COMPRESS_KV_SERVE` (tt/settings.py, default `sources` = before), `compress_kv_alias()` (tt/compressor.py), alias users in tt/runners/kv_contract.py |
| 15d373cd515 | `COMPRESS_KV_SERVED=bfp4_rows`: the served compressed KV as 320 B bfloat4_b row records; runner glue for the widened H2D record (cached_prefix + token window), `prev_token_ids` -> `take_engram_tail` | cherry-picked with hand merges. common/prefill: `prefill_chunk.py` merged with our media refs (records first, refs after the widened records; every layout argument now a keyword, his positional `token_window` collided with `max_refs`), runner / producer read `PREFILL_TOKEN_WINDOW` / `PREFILL_CACHED_PREFIX` (`_layout()` per call). Model: `TtServedRows(bfp4_served=)`, `ckv_records` / `bfp4_rows_decode`, served_configs / read_rows bfp4, `DS41DeviceState.take_engram_tail`, adapter `prev_token_ids`. Added: `lanes_ok` refuses the packed write_lanes path for a bfp4 slab (it would write bf16 rows into records). Not taken (outside DG.1's paths): his bringup/hooks.py and migration_configs.md edits; `TtServedRows` keeps `bfp4_served=False` so the hooks' component path is unchanged |
| 269a4a258a7 | re-apply the served slab's shard topology before a history gather | applied (see below) |
| 88104fa288f | every history-gather copy takes a freshly built topology | applied (see below) |

`COMPRESS_KV_SERVE` and `COMPRESS_KV_SERVED` are off by default (`sources`, `bf16`); `PREFILL_TOKEN_WINDOW` /
`PREFILL_CACHED_PREFIX` default 0 (the 12-byte record, as before).

### History-gather topology fixes against our current gather code

Our tt/history_gather.py has been refactored since his base: `_gather_full` (shared by `_full`, `prefetch_gather`,
`prefetch_gather_range`), `_tail` -> `_tail_part` (shared with `tail_prepare` / `tails_input`), the page-copy tail
(`pages_of`, POS_DYNAMIC hist) and `_pack_rows`. His `_served_topology` is `tt/served.served_topology(mesh, dedup)`,
built once per (mesh, dedup) and cached; `alloc_served` uses it too (one definition).

| his fix | still applies? | where |
|---|---|---|
| 269a: re-apply the slab topology at the top of `gather()` | yes, applied where the slab itself is the gather input: `_gather_full`'s slab branch (bf16 rows or bfp4_rows records), which every path that gathers the slab goes through (`_full`, `prefetch_gather`, `prefetch_gather_range` bf16, the hidden prefetch). Not at the top of `gather()`: our packed path gathers the record buffer, never the slab, so an unconditional re-apply there would be an extra host call per gather on the default path with nothing to fix | `_gather_full` |
| 88104: `_tail` part takes a fresh topology, not the slab's | yes: our `_tail_part` takes the slab's page copy (`pages_of`) under POS_DYNAMIC, which is the degrading case he hit | `_tail_part` |
| 88104: `_pack` / `_pack_rows` record buffer takes a fresh topology | yes (`_pack_rows` reads the slab through `ckv_bfp4_rows`, the slab's topology may already be degraded) | `_pack`, `_pack_rows` |
| (ours, same cause) `tails_input`'s concatenated tails | yes: it copied `first.slab.tensor.tensor_topology()`; now the fresh one | `tails_input` |

Nothing skipped. The topology is host metadata only: no device work changes.

## 2. Tests with tt-d-gen's real engine

All against tt-d-gen jazpur/dsv4-disag @ 05e48380113 (`BRINGUP_SERVER_REPO=/scratch/$USER/tt-d-gen-dsv4disag`, its
venv312 `tt_engine`), on the code of this report. Logs: /scratch/$USER/bringup/dg1_logs/.

| test | engine / mode | result |
|---|---|---|
| tests/bringup/contract/test_runner_dsv4disag.py (new) | real engine, chunk 5120, max_seq 10240, RuntimeConfig replay_window 128, handoff_tail 128, prefill_token_window 3, kv_block 64; runner PREFILL_CACHED_PREFIX=1, PREFILL_TOKEN_WINDOW=3, DS41_DECODER_SKIP=decode | **PASS**, 0 failures. Engine: a (slot 0, 2536), then follow-up a2 remounts slot 0 at resident 2496 (reused 2496; telemetry reuse_hits 1, reused_tokens 2496), b cold on slot 1 (3036). Chunks (0,0,2536), (0,2368,7488), (1,0,3036), (0,5120,10240): a2's replay starts at 2496 - 128 = 2368. Headers seen by the model: prev_token_ids = the prompt's 3 ids before start (PAD_ID x 3 at 0), global_write_start 2496 on both a2 chunks, 0 otherwise. Every served cache through the exported table vs golden (window KV drift / last-window, compressed KV r2 / r128, index K) within limits; snapshot configs judged on the encoder layers 0-19 only (DS41-240) |
| tests/bringup/contract/test_runner_contract.py (frozen) | real engine, its default config (12-byte record) | **PASS** (0 failures) |
| tests/bringup/contract/test_runner_smoke.py (frozen) | real engine | **PASS**: answer "We need answer one word. Capital of France = Paris" |
| test_cross_branch, chunk 8192, CROSS_SKIP off (single-chunk check) | vs CV.1's bt_cv1_8192 (model_bringup_batching 1f31160c342) | **0 of 91 entries differ**, record bt_dg1_8192 |
| test_cross_branch, chunk 8192, CROSS_SKIP=decode (the replay / cap / write_start workload) | vs bt_cv1_8192_decode | **0 of 140 entries differ**, record bt_dg1_8192_decode |
| gate DG.1 (cross_branch 5120 vs mb_cl1_5120 + determinism) | resident / safe runner | **NOT RUN: INFRA**. The safe runner refused the device open: host MemAvailable 240.0 GiB - expected load 200.2 GiB = 39.8 GiB left < 40 GiB reserve; 88 GiB unaccounted = driver leaks of earlier device opens (owner rule 2026-11-19). Fix: a node reboot (not mine to do, rule 19) |
| tests/test_header_tail.py (new; follow-up / prefix-hit on the replay path with the header's ids, stateless, ST.1's worlds) | resident, chunk 8192 | **NOT RUN**: first refused in the shared process (NeedsFreshProcess: its BATCH_MAX_SEQ 147456 needs another model), then the fresh process hit the same host-memory INFRA refusal |
| tests/test_compress_kv_served.py (ported, mesh only) | resident | **NOT RUN** (same INFRA) |
| contract tests test_cache_starts / test_kv_layout / test_adapter_acks at 5120; `orchestrator measure --task DG.1` | resident | **NOT RUN** (same INFRA) |

What the passes already show for the brief's bit-identity rule: at 8192 the ported code is byte-identical to the
pre-port branch (CV.1 records) with no window ids / cached prefix, in both the off and the decode workloads; the 5120
unit (the gate) is outstanding after the reboot. The replay path with header ids is exercised end to end by the real
engine (test_runner_dsv4disag: a prefix-hit follow-up, cached_prefix 2496, replay from 2368, served caches vs golden);
the stateless comparison (header ids vs ST.1's id history, other / wiped worlds) is test_header_tail, outstanding.

After the reboot, in order:
`gate DG.1 --check` (5120 cross-branch + determinism), then on the resident runner
`BRINGUP_CHUNK=8192 .../tests/test_header_tail.py`, `.../tests/test_compress_kv_served.py`, the 5120 contract tests
(`test_cache_starts.py`, `test_kv_layout.py`, `test_adapter_acks.py`), then `orchestrator measure --task DG.1`.

## 3. serving_contract.md (stale points, dsv4-disag citations)

Every point dsv4-disag changed is marked **dsv4-disag** with its file:line at 05e483801:

- Input: the 12-byte `{slot, start, end}` record -> 7 words `{slot, start, end, cached_prefix}` + 3 token ids, PAD_ID
  below 0 (engine/include/engine/pipeline/pipeline_types.hpp:56-63, 108-123; prefill_wire.hpp:52-75;
  engine/src/runtime/prefill_writer.cpp:250-259; pipeline_config.hpp:67); the runner settings that read it.
- Engram tail: from the record (stateless), the old per-slot id history only when no window is sent.
- Snapshot configs ride the last chunk's acks of any snapshot-handoff model (prefill_reader.cpp:273, types.hpp:246).
- handoff_tail: a PD prefill stops at decode_prompt_start = align_down(N - 128, 64) (types.hpp:109-116,
  backend_runtime.cpp:462-467, 1025-1030); LOCAL_PREFIX still computes to the prompt end (backend_runtime.cpp:1095-1096).
- "a recurrent slot always starts cold" no longer describes this model: replay_window and recurrent_state exclude each
  other (backend_runtime.cpp:158); follow-ups start at cached_prefix - 128 (backend_runtime.hpp:279-286), KV-only
  reuse (backend_runtime.hpp:276); the galaxy example (2536 then 10240: P 2496, chunks (2368, 7488), (5120, 10240)).
- P.51 is implemented by tt-d-gen now (stop P = decode_prompt_start, write_start = cached_prefix); the model runs
  `DS41_DECODER_SKIP=decode` for that engine.
- Worker deployment: RuntimeConfig replay_window / handoff_tail / prefill_token_window (types.hpp:235-243,
  bindings/python/src/engine_ext.cpp:303, 337-338) and the matching runner env.
- Open question 1 (decode format): dsv4-disag's own DS-V4 test table (engine/tests/integration/dsv4_tables.py:26-31) is
  an integration layout, not this model's; the ported bfp4_rows / alias options are noted as off. Question 6: still
  no DeepSeek-V4 entry in tools/launch_harness/tables.py:106-117; the handoff_tail rule entered the harness's prefill
  KV range (validation.py:60-69, checks.py:160-174).
- `prefill_chunk` signature: `global_write_start=` and `prev_token_ids=` passed by the runner when set.
