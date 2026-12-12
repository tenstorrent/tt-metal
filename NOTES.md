# Task 1709 notes (audio encoder stays loaded), state at 13:40 PST 12-12 (run 6679)

## Done
- Step 1 note to sulphur filed (6abb8e1a8336addb). Premise holds at d9649bb06011 (`ttp note FIRST` sent).
- Code + host test committed: 55a1ea4a7edc (pipeline_minimax_h3.py `_register_residency`, 21+/10-; new test
  `test_audio_encoder_stays_loaded_from_job_to_job_beside_a_kept_vae[keep|deallocate]` in
  models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py). Committed with
  `SKIP=check-models-do-not-import-tests` (pre-existing failure in models/tt_dit/tools/diffvae_bench.py:756).
- Rule: coresident + `vae_residency_mode == "keep"` (Blackhole 4x8, 4x32): the transformer no longer evicts the
  audio encoder; elsewhere evicted as before, with one log line through on_evict. Video VAE encoder NOT kept.
- Host tests: env `W=$PWD B=/home/smarton/fasth3/data/builds/ee42344e8464; export TT_METAL_HOME=$B
  PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib`, python
  /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider.
  On base (pipeline file of d9649bb06011): the new test, 2 FAILED. On the change: whole switch file
  `-k "not renders_each_way"` + models/tt_dit/tests/unit/test_residency.py: 16 passed, 2 deselected.
- Device memory: encoder 86,387,232 params = 345.5 MB fp32 a device (41 MiB a bank); task 1689's record gives
  1793.8 MiB largest free block a bank at the tightest point on 4x8 ref2va, so it fits.
- o671 progress recorded once (~13:37 PST).

## Not done (in order)
1. `ttp checks --target origin/ltx-rt --detach`, `ttp slop --diff d9649bb06011..HEAD`, ponytail review (opus
   subagent, $TTP_RUN_DIR/ponytail.json).
2. Device job (spec step 4): both arms in one job on yyz2-d30u08 (or yyz2-c21u08 if d30u08 load > 16). Reuse
   task 1707's driver: lane folder T/t1707 on the box, scripts in /home/smarton/fasth3/private/audio-ref/t1707/,
   notes /home/smarton/fasth3/data/t1707/NOTES.md. Arms = tree t1700/tree-d9649bb06011 with the base and the
   changed pipeline_minimax_h3.py. Rows: stage seconds, `load-cache MiniMaxH3AudioEncoder` line on request 2,
   bytes of the clip before/after. Then the weights-switch and task-switch device tests.
   Drivers go in tt-project/t1709/ (tp-commit), results in /home/smarton/fasth3/data/t1709 (machines change add).
3. Land: branch ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land off origin/ltx-rt, cherry-pick
   55a1ea4a7edc, `ttp push --detach`; `ttp note "landed: ..."`; note to sulphur; o671 receipt.
4. result.json: message < 3000 chars, self_check, no_push if landed by own push, followups (video VAE encoder
   residency; the rest of the audio-ref overhead: transformer switch, conditioning, per-step rows; the hook).

## State at 14:00 PST (run 6679, after the 4th compaction)

- Review 1 (opus ponytail) failed 55a1ea4a7edc: a kept encoder loaded after a denoise trace capture can be overwritten
  by a replay. Fix committed as d4a605ec8245 (`_prepare_audio_encoder` releases the denoise traces before a kept
  encoder's first load; test case added; docstring fixed). Host tests: 16 passed, 2 deselected.
- The vocoder trace holds its capture frees (decoder_minimax_h3_audio.py:149), so only the denoise traces are released.
- A ref2va build loads the encoder at warm-up and it now stays (346 MB a device) with no soundtrack job: say so.
- Land branch `ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land` off origin/ltx-rt d9649bb06011: ONE squashed
  commit of 55a1ea4a7edc + d4a605ec8245 with a corrected message. Review 2, `ttp checks --target origin/ltx-rt` and
  the push run on that head.
- `ttp checks` passed on the old head 1cd355b68b35 (4 checks).
- Device job: reuse task 1707's driver (`/home/smarton/fasth3/private/audio-ref/t1707/job1707.sh`, on-box
  `<lane>/t1707/`), arms = tree `t1700/tree-d9649bb06011` vs a copy with the changed pipeline file; own folder
  `<lane>/t1709`; drivers and later notes in `tt-project/t1709/` (project root, tp-commit); results in
  `/home/smarton/fasth3/data/t1709`.
- Next: review 2 + checks on the land head; device job on yyz2-c21u08 or yyz2-d30u08 (whichever is free); push; notes.
