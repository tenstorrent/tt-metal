# Task 1957: short condition buffer on the base H3 pipeline

## Stop condition (code read, 04:30 PST 12-16): not hit

- The mechanism is shared code since dc803793a692 (`_condition_video_buffer`, `_tt_cond_video_short`,
  `prepare_static_sources(condition_video_cap=...)`). The base default was None; Flash set 8192.
- Bytes: the buffer's row count feeds only the upload and the per-row `proj_in`; the source table keeps the
  cap's row layout; rows from the stream's end to the cap are never read (`_assembly_indices`). No clip byte
  can change. Flash measured 9 of 9 byte-equal on the device with this same code.
- Traces: the first request of an unbound buffer on a traced denoise runs untraced once and releases the
  denoise traces once (`_denoise`: `warm = ... and cond_bound`). The tree's own warm-up on the traced preset
  (7-rung ref2va ladder) binds both buffers in its ladder walk before the captures (top rung, ladder[1] and
  ladder[2] take the cap's buffer; the other rungs the short one).
- Serving (sulphur `ltx_server/worker.py`, read only): the 4x8 workers run `trace_denoise` off, so no trace
  release at all. Its ref2va warm cells (one picture, two pictures, the audio-ref cell) all fit 8192 rows, so
  they bind the short buffer at load. The cap's buffer is then first bound by the first long reference
  (a video clip, or more than eight 1344x768 pictures): one buffer allocation and a few program compiles.
  A traced worker warmed through `warmup(rungs=...)` must name one long-reference request too.

## Plan

1. Base default 8192 + one off switch `MINIMAX_H3_CONDITION_SHORT_ROWS=0`; Flash's override removed (same value).
2. Device job on blx04 (broker, 600 s): kit in `tt-project/t1957/`, from task 1949's branch.
3. Land, `landed:` note, note to sulphur.

## State

(see the bottom of this file for the newest entry)

### 04:50 PST 12-16 (run 7861, after the 3rd compaction)

- Code: 53e40f096f53 (base default 8192, off switch `MINIMAX_H3_CONDITION_SHORT_ROWS=0` read at each request,
  Flash's override removed; +10 -6). Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756` at the ltx-rt tip, not on this change.
- CPU: the three tests pass by exact id; the whole H3 host suite passes (976 passed, 3 skipped; run folder 7861
  `hosttests.log`), run the way `tt-project/harness/checks/h3-host-tests.sh` runs it.
- Kit: task 1949's files copied to `tt-project/t1957/` (not yet adapted or committed).
- Next: write `drive1957.py` + `run1957.sh` (one voice process, split on, 4 forwards, arms off/on by the env key,
  blocks: off w+3 timed, on first+3 timed, on with off's inputs and seeds for the byte pairs), device-lint,
  submit one blx04 broker job (`-t 600`, preemptable), hand off `waiting` on it.
