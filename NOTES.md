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

## State at 09:24 PST (after compaction 4)
- Code commit 4faae95565f6 (vocoder_ltx.py + test_h3_audio_ccl_preparation.py); notes commit 66a920069947.
- Box: yyz2-d35u02 is held by Quad task 15777's 12 h soak since 02:55 PST (to about 14:55 PST) -> move the
  device job to yyz2-c21u08 (only short shared CPU holds by FastH3 tasks) or yyz2-d30u08; write a `BOX:` note.
- Device plan: copy 1740's stack (project root `tt-project/t1740/swap/{drive1740.py,job1740.sh,send1740.sh}`)
  to `tt-project/t1772/` here as drive1772.py / job1772.sh / send1772.sh. Driver TOKEN gets an optional
  repeat suffix (`-r2`) so the third clip (243 again) has its own name. Overlay tree on the box:
  `cp -al t1757/tree-3dba04a274bc t1772/tree-4faae95565f6` + rsync of the Python files that differ.
  Plan `lex4s-n243-f4-a-s44,lex4s-n124-f4-a-s44,lex4s-n243-f4-a-s44-r2`, label `t1772lx-served`, budget 570.
- Read from results.jsonl: frames_sha256 / audio_sha256 / latent_sha256 of clip 3 against clip 1;
  audio decode seconds = marks `audio:end - audio:start`; middle clip's sound from frames/<name>.audio.npy.
- Still to do after the job: ttp slop, ponytail lane (opus subagent), ttp checks --target origin/ltx-rt,
  land branch + ttp push --detach, `landed:` note, reply note d6472bbdfa81e048, result.json.
