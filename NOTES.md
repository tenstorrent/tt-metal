# Task 1783: ErosMax split recipe (2 small + 2 full) with a voice reference

State at 13:05 PST 12-13 (run 7052):
- Step 1 done: note `FIRST: split + voice:` sent about 13:00 PST. Lifting the check in `_first_pass` alone is not
  enough: the small stage builds a plain first+last layout (pipeline_minimax_h3.py `_denoise_lowres`), passes no
  block list to `_denoise`, and `_call_ref2va` makes no small copies of the start/last pictures.
- Step 2 design (in work): `_call_ref2va` makes the small stage's layout, block list and small picture rows when
  the recipe's keys ask and every reference is a sound or an anchored picture; `_denoise_and_decode` hands them
  to `_first_pass` and `_denoise_lowres`. A free reference picture or video keeps one pass with the log line.
- Next: code + CPU test in test_lowres_steps_minimax_h3.py; rule file under /home/smarton/fasth3/data/split-voice/
  before any clip; one device job on yyz2-d30u08 (arms A 2+2 voice, B 2+2 plain, C one pass voice; seeds 42-44).
- Task 1777's driver, pictures and noise: /home/smarton/fasth3/data/stream-2p2/.

State at 13:15 PST (3rd compaction; no code edited yet). Design, exact:
- New keyword `lowres_job` on `_denoise_and_decode` = `(small layout, {"condition_spec": ..., "reference_kinds": ...})`,
  default None; handed on to `_first_pass` and `_denoise_lowres` (test_decode_order's `_lowres` stubs take
  `*request` / `*rest`, so pass it positionally before `stage=`).
- `_first_pass`: no_form only when `lowres_job is None`.
- `_denoise_lowres`: with a `lowres_job` use its layout and add its dict to the small `_denoise` call; the audio
  rows `[cond | target]` go through as they are.
- `_call_ref2va` after `_build_schedulers`: gate `LOWRES_STEPS_ENV in os.environ` and every reference a sound or an
  anchored picture and `_lowres_stage(...)` a tuple; small copies of the anchored pictures
  (`prepare_keyframe_image(image, h*ratio, w*ratio, True)`), encoded in the same `encode_references` call
  (prepared + small, video rows split at the full-size count), noised like fl2va's (`lowres_noise_rows`);
  small layout from `build_ref2va_packed_sequence` at the small size; block list from `split_condition_blocks`.
- Tests: test_lowres_steps_minimax_h3.py (unit via `_run_lowres`, request-level via `pipeline(references=...)`).

## State at 13:20 PST 12-13 (4th compaction)

- Code change committed: af29dda7adec (pipeline_minimax_h3.py only, 92 added lines). Not yet run.
  Commits that touch models/ need `SKIP=check-models-do-not-import-tests git commit ...`: that hook
  fails on models/tt_dit/tools/diffvae_bench.py:756, an LTX file on the base, not ours.
- Tests: being written in models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py
  (request-level first + last + voice, voice alone, a free picture keeps one pass, key unset; a
  `_run_lowres` case with a `lowres_job`). Then run them on base 46dfa072d6a5 too (must fail there).
- Next: rule file under /home/smarton/fasth3/data/split-voice/ (never rewritten) before any clip is
  opened; read task 1777's driver in /home/smarton/fasth3/data/stream-2p2/ and the voice driver; stage the
  tree on yyz2-d30u08 (`ttp machines change add`), one job (arms A, B, C, seeds 42-44) under
  `ttp lock yyz2-d30u08`, detached; then scoring, ROWS and PATHS notes, landing if every line holds.
