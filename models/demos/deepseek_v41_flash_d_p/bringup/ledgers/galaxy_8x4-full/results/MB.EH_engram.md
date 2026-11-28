# MB.EH: engram host levers from the batching branch (EH.1) on model_bringup

OWNER 2026-11-28. Galaxy 8x4, 5120-token chunks, `BRINGUP_POS_TOKENS=agentic_cc`, `DECODER_SKIP=decode`, resident
engram table, C++ host path, layers 0-20, history 139264. Op / host level only; MB.EHL is the ladder.

## What came over (from 48a19fa27ff, adapted)

| piece | where | switch | default |
|---|---|---|---|
| single path in upload pieces below the 32 MiB pinned-write threshold (`TtEngramRows.upload_pieces`, `allocate_tp(s, pieces)`, `fill_tp`'s pieces branch through `stage_tp`; the pieces concatenated on the device in `take_engram_rows`) | tt/engram.py, tt/model.py | `ENGRAM_SINGLE_PIECES` (tt/settings.py) | on |
| one staging a (q, pieces), kept (`_staging_tp`) | tt/engram.py | (none: same bytes, same buffers) | - |
| not brought: the glued one-call job (`ENGRAM_GLUED_ONECALL`, `glued_job`): model_bringup has no glued / packed path | - | - | - |

HP.1's idle map is built on the batching branch's packed harness (tests/packed, tt/packed_device), which
model_bringup does not have. So its records and EH.1's lever A/B were added to model_bringup's single-request idle map
(tests/perf/test_host_idle_map.py: `host_wall_ms_* / host_device_ms_* / host_exposed_ms_* / host_engram_*`, and
`IDLE_LEVERS`). The rest of HP.1's segment map was not ported.

## The 5120 chunk: the lever does not engage

A chunk's TP-sharded engram rows are S x 6144 x 17/16 bytes per layer. That is the mesh total, so it is the same on
every box. At 5120 rows this is **33,423,360 B**, under tt-metal's 32 MiB threshold (33,554,432 B;
`tt_metal/impl/tensor/pinned_upload.hpp:20`). Today's one upload is therefore already the non-blocking write, and
`upload_pieces(5120)` = 1 on every box with the switch on or off. Pieces start above 5140 rows: at 8192 the model
takes 2 pieces (test records `engram_single_pieces_5120 = 1`, `engram_single_pieces_8192 = 2`). DS41-408.

## Byte identity (gate unit `test_engram_onecall`, host only)

Each chip's bytes from `stage_tp(pieces=p)`, laid back to back, are compared with the one-upload `fill_job` staging.
Setup:
- meshes 8x4, 4x4, 2x4 and 2x2;
- chunks 5120 and 8192;
- three cases: a steady chunk, a request start (32 ids then the engine's pad), and a padded last chunk;
- p = 2 and 4 where a share splits into whole tiles, plus the model's own count;
- the real layer-1 hasher and prompt, over a sparse table of the real size.

The staging cache was checked too: the (q, 1) and (q, p) stagings alternate without being rebuilt. Result: **51
cases, 0 bytes differ, 0 rebuilds** (`engram_onecall_mismatch = 0`). On the 8x4 at 5120 (q = 160) only p = 1 splits
into tiles.

## In-load A/B (as EH.1): ENGRAM_SINGLE_PIECES off vs on, single 5120 at 139264

Method: `IDLE_LEVERS=ENGRAM_SINGLE_PIECES`. Each value is warmed once, then 7 rounds alternate off / on. Each round
is one shipped run plus one engram-before run (X.10). Values are medians in ms. Resident request
`20261128-132129-a84324`, log `resident/logs/20261128-132128.run0.log`.

| value | wall | engram-before wall | engram exposed | L1 job span / upload | L14 job span / upload |
|---|---|---|---|---|---|
| off | 71.81 (70.0-75.8) | 68.80 | 3.01 | 4.91 / 1.55 | 4.80 / 1.28 |
| on | 70.66 (69.7-88.4) | 68.54 | 2.12 | 4.78 / 1.49 | 4.47 / 1.16 |

**Verdict:** this is noise. Both values run the same code path (one upload, p = 1); the -1.15 ms wall is inside the
walls' spread (~70-76 ms). The shipped behaviour at 5120 is unchanged. The lever pays only for chunks above 5140
rows (EH.1 at 8192: L14 upload 13.7 -> 1.8 ms, wall -2.2 ms at 139264).

## The idle map (gate unit, defaults: ENGRAM_SINGLE_PIECES on)

| case | wall (clean median) | device busy (rt, longest-span chip) | exposed | engram-before wall | engram exposed |
|---|---|---|---|---|---|
| single5120 p139264 | 71.53 | 61.48 | 10.04 | 68.67 | 1.95 |

These are repeated-position walls (rule 20c): the same ids, rows and position every timed run, so they are a best
case.

## Re-run

```
# gate (bytes + idle map + determinism)
PYTHONPATH=$PWD python -m models.demos.common.bringup gate MB.EH --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
# this report's A/B (resident runner)
BRINGUP_CHUNK=5120 DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode IDLE_POS=139264 IDLE_LEVERS=ENGRAM_SINGLE_PIECES scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_host_idle_map.py
```
