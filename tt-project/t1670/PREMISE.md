# Task 1670: Flash first clip after warm-up, 13 s in the audio stage: premise check (2026-12-09 14:50 EST)

Verdict: the premise is false. A served Flash worker does not pay the audio compile in its first request, and the
tree's default warm-up already compiles the audio decode at every served length. No tree change is needed; nothing
was pushed and no device job ran.

## Where task 1661's 13.00 s came from

Job fl1661w5 (tree 29a433ebbce3, yyz2-d30u08, first clip at 13:39 EST) turned the audio warm off itself:
- `tt-project/t1661/job1661.sh:109` sets `MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1`.
- `tt-project/t1661/drive_flash1661.py:771-772` sets `pipeline.trace_audio = False` before `_warmup_on_init()`
  ("clips decode audio untraced").
- `pipeline_minimax_h3.py` `warmup()`: `if not skip_decode_warm or trace_audio: cache.warm_stage(self._warm_audio_decode, ...)`.
  With both switches set this line is skipped. The warm-up's own generations run at 5 s, so the first 10 s clip
  compiled the 10 s audio decode inside its audio stage.
- `/home/smarton/fasth3/data/t1661/out/fl1661w5/run.log`: no `audio decode warmed` line; clip 1
  `program cache misses: {'encoder': 49, 'vae_encode': 0, 'denoising': 1, 'audio': 204, 'vae': 0}`, every later clip `'audio': 0`.
- Clip 1 reconciles: 1.268 s before denoise + 13.507 s denoise + 13.00 s audio + 1.491 s VAE = 29.266 s (call_s 29.266).
  The 13.00 s is about 12.6 s of compile (204 programs) plus the 0.40-0.46 s untraced decode of the later clips.

With the switch unset (the tree's default) `_warm_audio_decode` decodes one zero latent per served length
(`MINIMAX_H3_DURATIONS_S`, 4 to 15 s: 12 lengths), and `_capture_audio` traces each. Audio programs are keyed by clip
length, not by canvas. `models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py` already pins that `warmup` runs
the audio warm and what the skip switch does to it.

## What a served box does (sulphur's worker, read-only)

Sulphur's worker never calls the tree's `warmup()` (`ltx_server/worker.py`: `create_pipeline(..., warmup=full)`, full only
with `H3_WARMUP=full`). At each load it builds the audio decode itself (`_h3_build_idle_audio`) and captures a trace per
length (`_h3_capture_audio_traces`).

blx04 broker log `/var/log/tt-device-broker/2026-12-09_143306_478.log` (model h3-hyperflow-flash, load 09:33-09:35 EST):
- `PERF|load|h3_audio_built lengths=178,207,263,292,320,377,405,547,603 took=43.0s` (9 lengths: 4, 5, 6, 7, 8, 9, 10, 13, 15 s),
  then 9 `PERF|audio_trace_kept length=N captured` lines.
- First request after the load, job 8610 (first + last 1344x768, 5 s):
  `program cache misses: {'encoder': 70, 'vae_encode': 131, 'denoising': 86, 'audio': 0, 'vae': 0}`, `generate_wall=19.789s`.
- First 10 s request, job 8611: `{'encoder': 0, 'vae_encode': 0, 'denoising': 20, 'audio': 0, 'vae': 23}`, `generate_wall=16.494s`.
- Repeats: job 8612 (5 s) 6.675 s, jobs 8613-8616 (10 s) 15.2-15.7 s, all misses 0.

So on the served box the audio stage of the first Flash request compiles nothing. The load pays 43 s for it
(42.4 s in job 477's load of the same morning).

## Seen on the way (not audio, not the tree's)

The first Flash request after that load still took 13.1 s more than its repeat (19.8 s against 6.7 s), from 287
program builds in the prompt encoder, the VAE encode and the denoise at a shape that is not the worker's own
(its warm mark is 107 frames 1536x672). That is the serving worker's load design ("other lengths compile in the
first job at them"); told to sulphur by note.

## For FastH3's own proof drivers

A driver that keeps `MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1` with `trace_audio = False` must call
`pipeline._warm_audio_decode()` after `_warmup_on_init()` (it adds a few seconds per length it warms), or leave the
process-first clip out of its audio and whole-clip rows.
