# t659: traced H3 audio decode fails on a stale prepared CCL record

Base: origin/ltx-rt 649f52ce79a. Fix commit: 98102a9a5f1 (branch ttp/t659-h3-traced-audio-decode-recover-when-the-).

## Confirmed cause (code + sulphur f202 logs, run 12458 broker.f202.h3-*.log)
1. ltx-server's h3_shape_warm runs its warm gens with `pipeline.trace_audio = False` (f202's older version: all of them).
2. `_decode_audio` then wraps the untraced decode in `_audio_ccl_transient()` (trace_audio False, not warming, not
   persistent). The vocoder's eager pass records its CCL buffers (`_prepared_audio_ccl[key] = (manager, used)`), and
   the 'np' (1,34,1024) FP32 ping-pong pair it first allocated is freed and popped when the transient scope exits.
3. The record survives with the freed buffers. `_h3_guard_audio_trace` releases traces only if something new compiled,
   so it does not release. The first served gen (trace_audio True) finds a record with the same manager, so #647's
   eager-warm path (48aa8e0d444) is skipped, and `audio_buffer_scope(buffers)` -> `_check_audio_buffer` raises
   `audio CCL buffer ('np', (1, 34, 1024), DataType.FLOAT32) is not prepared` (vocoder_ltx.py:502, manager.py:325/337).
   Every f202 H3 worker log fails exactly there, at the first served ad.generate after PERF|load|h3_shape_warm.

## Fix (98102a9a5f1)
- `CCLManager.audio_buffers_current(prepared)`: True while every buffer a record names is still the cached one
  (identity check factored out of `_check_audio_buffer` into `_audio_buffer_matches`; behaviour of the check unchanged).
- `Vocoder.forward_device_BTC(traced=True)`: a record with the same manager whose buffers are no longer current is
  dropped; if this shape's own trace is live, `release_trace()` frees this decoder's traces; then #647's eager warm on a
  copy runs and the capture follows. A valid record goes straight to the trace as before. A stale record with only
  another shape's trace live still raises (no eager warm may run under a live trace), as the existing tests require.

## CPU tests
New (test_h3_audio_ccl_preparation.py::PreparationTest): test_stale_record_from_a_transient_untraced_decode_warms_and_captures,
test_stale_record_with_its_own_trace_live_releases_and_recaptures, test_valid_record_goes_straight_to_capture.
Without the vocoder change the first two fail with the production error text ("audio CCL buffer ('np', ...) is not prepared").
With it: test_h3_audio_ccl_preparation.py + test_trace_release_minimax_h3.py: 22 passed (15 subtests).

## Device checks (blx04 broker, one at a time; chain659.results)
| unit | tree | job | rc | result | output md5 |
|---|---|---|---|---|---|
| (a) flow-base | 649f52ce79a | 755 | 1 (expected) | REPRO: `audio CCL buffer ('np', (1, 34, 1024), DataType.FLOAT32) is not prepared` at vocoder_ltx.py:502 -> manager.py:325/337, the f202 error | none |
| (b) flow-fixed | 98102a9a5f1 | 756 | 0 | untraced warm, then traced served gen writes mp4 (video+audio); 2nd gen replays the audio trace bit-identically; program cache misses 0 | 5c59595653df001607288383ba3cdb08 |
| (c) e2e-fixed (M-e4c7, #648 job 731's test_turbo_end_to_end[blackhole-4x8-5s]) | 98102a9a5f1 | 757 | 0 | fl2va 1344x768 124f, video+audio | 1a2d1a3fbea8389cce37bb9e5ac9f9b1 (same md5 as #648 job 731) |

Flow driver: t659/test_t659_flow.py (ltx-server-style: build with warmup, untraced warm gen, then traced gens; copied into
the tree only for the job, not part of the code commit). CPU tests on the fixed tree (t659/cpu659.sh, 31 exact ids):
32 passed, 15 subtests passed.
Videos: /home/smarton/fasth3/data/t659/out_flow_fixed/mp4/flow_s0.mp4 (still flow_s0_t3s.png: fox in snow, looks right);
/home/smarton/fasth3/data/t659/out_e2e_fixed/home/h3_turbo_artifacts/fl2va_turbo_1344x768_5s_4fwd.mp4 (still *_t3s.png).
Streams (ffprobe): video 5.17 s, audio 5.21 s in both.
Chain run 2606 (rc 0), 2026-11-13 21:42-22:17 PST.
