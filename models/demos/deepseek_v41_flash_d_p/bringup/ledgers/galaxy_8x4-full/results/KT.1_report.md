# KT.1: the serial key-tail send (Keys.finish) off the critical path (PACKED_KEY_TAIL)

OWNER 2026-12-04 perf, PK.2 fix 4. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), PL.3's packed switches.
Switch: `PACKED_KEY_TAIL` (tt/settings.py), `serial` = today (the default until accepted, as the task says), `early`
= the change. Read per call (hooks batch_call_settings + batch_call_apply). Bytes identical: the same decode and the
same owned send programs move; no new program.

## Answer

1. **(a) Why source 2's send is 2-5x slower: the device is idle when the send is launched, and the send then waits
   for its own launch to reach all 32 chips.** It is not placement, route or contention.
   - Op-level stamps of the owned key send alone, on the held mesh (`tests/perf/test_kt1_key_send_stamp.py`; 4 and 8
     segments x 1024 rows, the model's geometry):

     | device before the send | worst chip | median chip | least chip |
     |---|---|---|---|
     | idle (drained, as after a host gap) | 0.18-0.36 ms | 0.18-0.34 | 0.17-0.33 |
     | idle, launched after a 2 ms host sleep | 0.19-0.27 | 0.19-0.25 | 0.18-0.24 |
     | busy (queued behind a ~1 ms op) | 0.077-0.082 | 0.067-0.072 | 0.054-0.056 |

     These match PK.2's source 2 (0.20-0.28 ms, least chip as slow as the worst) and sources 8 / 14 (0.05-0.10).
   - Why: the send's home core waits for "started" from every destination chip (tt/owned_gather.py). On an idle
     device the send's span on each chip becomes the host's launch of the send to all chips.
   - Host cost of one owned send (device kept busy, so nothing blocks): 116-184 us a call. Of that, the native
     chunk_program call is ~60 us and the Python geometry checks (`_geom`: `str(memory_config())`, shape, dtype for
     out, the first buffer and every entry) are 27-43 us. A stamp program costs 23-33 us.
   - Source 2 is reached with the device idle because layer 2's span is host-bound at these histories. The tails
     region at layer 2 "computes" 1.3 ms at 51,200 but 0.22-0.9 at 262,144 for the same three steps (q_a, gates,
     query). Its true device time is ~0.21 ms, as at layers 8 / 14; the rest is the device waiting for the host's
     enqueue.
2. **(b) The change moves the exposure. It does not remove it** (24 cells, ABBA, one load; table below):
   - The serial key tails drop by 0.36-0.47 ms in every cell (0.39-0.50 -> 0.03).
   - The tails regions grow by 0.32-0.43 ms in every cell. At layer 2 the late send's launch now waits at the
     region's end, which is the same host-bound idle.
   - Net exposure (stamps, worst chip): median -0.02 ms (-0.14..+0.18; 14 of 24 lower).
   - rt device: median -0.05 ms (13 of 24 lower; spread -0.75..+2.65, noise).
   - Wall: median -0.12 ms (16 of 24 lower; spread -1.1..+1.9, noise).
   - ttnn calls: equal. Program builds after warm-up: 0 on both sides in every cell.
   - Where it pays: in the one stamped run where layer 2 was device-bound (262,144, device ahead of the host), source
     2's key send was hidden: 0.064 ms past instead of 0.25 serial. At 8 / 14 the region computes ~0.21 ms beside a
     tails send that fills it, so their key sends stay exposed (0.04-0.10 ms past, as serial).
3. **What would remove the source-2 time: less host work in layer 2's span, not a different device placement.**
   - The owned send's Python checks: ~30-45 us a call, on ~12 owned sends a chunk (hist / tail / key pieces / key
     tails) = ~0.4-0.5 ms host a chunk. Cache the per-geometry key; check entries by shape and dtype only.
   - The native call's ~60 us host cost.
   - Not done here: one idea per pick, and it is host-side work outside this switch.

## Before / after per packing and position (median of 2 x ABBA halves; stamps 12 runs, walls 16, rt 2 a side)

ms a chunk, serial -> early. "serial key tails" = Keys.finish windows. "tails regions" = the three tails regions'
stalls + past. "exposed" = every region + serial window, worst chip.

| case | kind | history | serial key tails | tails regions | exposed total | rt device | wall | ttnn calls |
|---|---|---|---|---|---|---|---|---|
| 2x4k | steady | 51200 | 0.451 -> 0.031 | 0.031 -> 0.424 | 0.538 -> 0.507 | 81.12 -> 81.04 | 93.1 -> 92.1 | 673 -> 673 |
| 2x4k | resumed | 51200 | 0.475 -> 0.031 | 0.029 -> 0.407 | 0.564 -> 0.492 | 81.42 -> 80.87 | 92.4 -> 92.5 | 673 -> 672 |
| 4x2k | steady | 51200 | 0.474 -> 0.033 | 0.030 -> 0.459 | 0.546 -> 0.541 | 81.96 -> 81.76 | 93.9 -> 93.7 | 673 -> 673 |
| 4x2k | resumed | 51200 | 0.454 -> 0.033 | 0.029 -> 0.422 | 0.517 -> 0.517 | 81.32 -> 81.53 | 93.4 -> 93.0 | 673 -> 673 |
| 4x1792s | steady | 51200 | 0.469 -> 0.033 | 0.030 -> 0.429 | 0.545 -> 0.510 | 82.83 -> 82.34 | 94.7 -> 95.3 | 672 -> 672 |
| 4x1792s | resumed | 51200 | 0.472 -> 0.033 | 0.030 -> 0.409 | 0.539 -> 0.497 | 82.31 -> 82.13 | 94.7 -> 94.0 | 673 -> 672 |
| 8x1k | steady | 51200 | 0.497 -> 0.036 | 0.029 -> 0.457 | 0.565 -> 0.541 | 83.78 -> 84.86 | 97.6 -> 98.0 | 672 -> 673 |
| 8x1k | resumed | 51200 | 0.501 -> 0.036 | 0.031 -> 0.451 | 0.588 -> 0.528 | 84.02 -> 84.84 | 97.5 -> 96.9 | 673 -> 673 |
| 2x4k | steady | 131072 | 0.417 -> 0.031 | 0.028 -> 0.385 | 0.836 -> 0.824 | 82.23 -> 82.91 | 93.2 -> 93.2 | 673 -> 673 |
| 2x4k | resumed | 131072 | 0.423 -> 0.031 | 0.032 -> 0.391 | 0.938 -> 0.846 | 82.94 -> 82.86 | 94.1 -> 93.2 | 672 -> 673 |
| 4x2k | steady | 131072 | 0.426 -> 0.032 | 0.031 -> 0.384 | 0.935 -> 0.888 | 83.12 -> 83.26 | 95.0 -> 94.1 | 673 -> 673 |
| 4x2k | resumed | 131072 | 0.428 -> 0.032 | 0.029 -> 0.404 | 0.917 -> 0.929 | 82.83 -> 83.03 | 94.5 -> 94.0 | 673 -> 673 |
| 4x1792s | steady | 131072 | 0.431 -> 0.033 | 0.030 -> 0.409 | 1.008 -> 0.943 | 83.03 -> 83.02 | 94.1 -> 96.0 | 672 -> 673 |
| 4x1792s | resumed | 131072 | 0.451 -> 0.033 | 0.031 -> 0.402 | 1.025 -> 0.902 | 82.99 -> 83.42 | 94.9 -> 94.9 | 672 -> 672 |
| 8x1k | steady | 131072 | 0.445 -> 0.036 | 0.031 -> 0.426 | 0.942 -> 0.973 | 83.89 -> 86.54 | 97.1 -> 96.5 | 673 -> 672 |
| 8x1k | resumed | 131072 | 0.438 -> 0.036 | 0.030 -> 0.421 | 0.948 -> 0.960 | 83.95 -> 83.72 | 96.1 -> 96.1 | 672 -> 673 |
| 2x4k | steady | 262144 | 0.388 -> 0.031 | 0.032 -> 0.354 | 1.635 -> 1.693 | 87.89 -> 87.15 | 98.6 -> 98.5 | 677 -> 676 |
| 2x4k | resumed | 262144 | 0.390 -> 0.031 | 0.028 -> 0.347 | 1.716 -> 1.723 | 87.43 -> 88.15 | 97.9 -> 97.8 | 676 -> 677 |
| 4x2k | steady | 262144 | 0.397 -> 0.035 | 0.029 -> 0.357 | 1.642 -> 1.756 | 88.47 -> 87.92 | 98.6 -> 97.6 | 676 -> 676 |
| 4x2k | resumed | 262144 | 0.402 -> 0.034 | 0.028 -> 0.383 | 1.673 -> 1.537 | 88.10 -> 87.48 | 97.4 -> 99.0 | 676 -> 676 |
| 4x1792s | steady | 262144 | 0.414 -> 0.034 | 0.029 -> 0.369 | 1.487 -> 1.520 | 87.20 -> 86.97 | 97.9 -> 98.5 | 675 -> 675 |
| 4x1792s | resumed | 262144 | 0.410 -> 0.033 | 0.029 -> 0.356 | 1.505 -> 1.433 | 87.32 -> 87.03 | 98.2 -> 97.2 | 675 -> 674 |
| 8x1k | steady | 262144 | 0.416 -> 0.036 | 0.028 -> 0.384 | 1.340 -> 1.451 | 87.82 -> 87.88 | 100.5 -> 99.4 | 676 -> 676 |
| 8x1k | resumed | 262144 | 0.435 -> 0.036 | 0.028 -> 0.379 | 1.295 -> 1.478 | 87.74 -> 88.81 | 99.7 -> 100.0 | 676 -> 676 |

Medians of the deltas (early - serial) by history:
- 51,200: exposed -0.03, device -0.13, wall -0.26.
- 131,072: exposed -0.03, device +0.17, wall -0.21.
- 262,144: exposed +0.05, device -0.25, wall -0.09.

All within the noise: perf_guide s10 gives +-2-3 ms device and +-3 ms wall.

## The changed step's device time

The changed step is the key tail send of each source, plus the place where its decode runs.
- Source 2:
  - Serial: 0.20-0.28 ms window (send 0.20-0.24), with a 0.03-0.04 ms host gap before it.
  - Early: 0.18-0.22 ms of stall at the end of tails region 2 (stall <- tail:2), then 0.024-0.029 past (keys:2).
- Sources 8 / 14:
  - Serial: 0.04-0.10 ms.
  - Early: 0.04-0.10 ms past the region (keys:8 / keys:14).
- The decode: one unpack_fp8_rows_targets either way (the same program, outside any region), now right after the
  compressor's writes instead of in the indexer step.

## What changed (code)

- `tt/settings.py`: `PACKED_KEY_TAIL` (serial default, early).
- `bringup/hooks.py`: call-time switch (batch_call_settings, the snapshot refresh in batch_call_apply).
- `tt/packed_onecall.OneCall.attention`: at a KV source layer, after `_compress`, it calls `GluedCall._early_keys`
  before `Hide.tails`.
- `tt/packed_glued.GluedCall`:
  - `_seg_keys`: the indexer's per-segment decode loop, factored out and shared with `_index_dynamic`.
  - `_early_keys`: decodes every segment's rows [0, hi) now (memo + KeyBuffer.holds as before, so the indexer's
    `_keys` is a hit) and marks the source early. It does so only for owned keys on the dynamic indexer path, with an
    owned tails group and no gather engine. Every other case keeps serial.
- `tt/owned_keys.Keys`:
  - `_rest`: the pieces no region ran, then rows [h, hi). It is the old finish body, unchanged in order.
  - `mark_early` and `tail_gathers(s)`: build those sends as ONE region gather. `finish` then finds the buffer done.
- `tt/gather_hide`:
  - `Split.region(late=...)`: gathers enqueued after the last step's launch, so they hold no compute launch; the
    clear joins them.
  - `Hide.tails`: in the owned-group branch it passes `keys.tail_gathers(s)` as late, after the region's planned key
    pieces have been taken.
- Ordering: the decode runs before the region load. `load_sub_device_manager` drains the workers in flight
  (SubDeviceManagerTracker::reset_sub_device_state), so the send reads finished rows. The score reads the gathered
  buffer after the region's clear.
- Per-chunk values (rule 20): no new value. The send's ranges, map and addresses are OwnedSend's common value slots,
  as before. No region (count, grid) pair changes: the tails region adds a gather of the same kind its key pieces
  already use. Both switch values use only programs runtime.compile builds; builds after warm-up were 0 in all 48
  sides.

## Accuracy

Change on (`DS41_PACKED_KEY_TAIL=early`), on the final code: `gate KT.1 --check` PASS, 195 metrics ok. That covers:
- determinism: 0;
- chunk8192_reference: err_layer / err_final_hidden within their noise floors (final 0.139 / 0.134 against 0.259 /
  0.242), top5 overlap 1.0;
- fast tier: isolation checks 0;
- no_rebuild: 1, with 0 builds after warm-up;
- the three wall ladders: rc 0.

`orchestrator measure --task KT.1` also ran: no_rebuild and the 4x2k / 4x1792s / 8x1k walls, rc 0.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    # (a) the send alone, held mesh, seconds:
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_kt1_key_send_stamp.py"
    # (b) the ABBA A/B, one load, ~13 min after the load (raw: /scratch/$USER/kt1/ab.json):
    python -m models.demos.common.bringup.devjob start kt1ab -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV KT1_WALLS=8 KT1_STAMPED=6 KT1_RUNS=1 scripts/run_safe_pytest.sh --run-all \
      --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_kt1_key_tail_ab.py"

## Overseer notes

- OV-3: nothing padded or inflated; no kernel touched (a placement of existing sends and decodes).
- OV-119: done. test_packed_fast_tier asserts (wall - bench.compile_s) <= 330, records packed_fast_tier_serving_s,
  and still records packed_fast_tier_s. DS41-488's Fix line is updated.
