# t1772 notes (H3 audio decoder: prepare an unwarmed clip length itself)

## Done (09:16 PST 12-13)
- Code commit 4faae95565f6 on ttp/t1772-... (base cbe00d7cae34 = ltx-rt tip): vocoder_ltx.py traced branch
  releases this decoder's traces, warms eagerly, captures. Test file updated.
- New test id: models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py::PreparationTest::test_new_shape_with_a_live_trace_releases_then_warms_and_captures
  - on base cbe00d7cae34 (my test file on base code): 1 failed, RuntimeError "audio CCL is not prepared for this decoder/shape; warm before capture"
  - with the change: test_h3_audio_ccl_preparation.py + test_ltx_audio_trace_control.py -> 45 passed, 71 subtests passed
  - command: PYTHONPATH=$PWD /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --noconftest <tests> -q -p no:cacheprovider
- Two tests failed on the tip before my change (fake pipelines lacked _audio_encoder_kept, read by warmup() since 75052f5a2643): fixed in the same commit.
- pre-commit on the two files: all hooks pass except "Forbid models from importing the tests package", which
  names models/tt_dit/tools/diffvae_bench.py:756 (not my file, last touched by 978935ae2fce; fails on the tip too).
- LTX: Vocoder without prepare_audio_ccl returns before the changed branch; LtxUnchangedTest + test_ltx_audio_trace_control.py pass.
- test_trace_release_minimax_h3.py needs a real ttnn: only through `ttp checks --target origin/ltx-rt`.
- Order o788 (msg 5339, loudness/Flash): not this task's; nothing changed for it.

## Next
1. Device job on yyz2-d35u02 (lock yyz2-d35u02, folder /mnt/raid/smarton/fasth3-d35u02): occupancy, activity,
   find staged tree of today's tip, overlay vocoder_ltx.py, one process 10 s -> 5 s -> 10 s LightX2V 4 forwards,
   start picture /home/smarton/fasth3/data/t1431/frames/ex4-first.png, 1344x768, seed 44, body <= 570 s.
   Notes FIRST: / ROWS vocoder shape:. Template: tt-project/t1740/.
2. ttp slop, ponytail lane (opus), ttp checks --target origin/ltx-rt, land branch + ttp push --detach,
   note landed:, reply d6472bbdfa81e048, result.json.
