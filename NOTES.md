# t1754 notes (run 6929)

Done:
- 3dfc94ee4399 clean-ups (items 3 and 4; items 1 and 2 were already fixed by 3dba04a274bc).
- 6ceac9d5d3ef reuse on the reference route (prompt_reuse_key takes references; _call_ref2va goes through
  _encode_request_prompt). CPU: test_prompt_reuse_minimax_h3.py 10 passed on the head; the new test fails on the
  base pipeline source (TypeError: takes 4 positional arguments but 5 were given).
- CPU test wrapper: tmp/py.sh (build /home/smarton/fasth3/data/builds/7521c0d87053).
- Commit hook check-models-do-not-import-tests fails on untouched models/tt_dit/tools/diffvae_bench.py:756
  (same on origin/ltx-rt): committed with SKIP=check-models-do-not-import-tests.

Next:
1. Driver for yyz2-d30u08 under tt-project/t1754/ (copy of task 1725's /home/smarton/fasth3/data/t1725/tip/u/
   job1725u.sh + drive1725u.py + tip2.sh, with two arms: reuse on, reuse off made in the driver).
2. Device case (test_audio_encode_as_the_pipeline_builds_it) once, then the served-order job once, under
   `ttp lock yyz2-d30u08`; bytes against /home/smarton/fasth3/data/t1725/box9/srv/head.
3. ttp slop, ponytail lane (opus), ttp checks --target origin/ltx-rt, land from a -land branch with ttp push.
4. Serve line, note to sulphur (thread a14562aa1a4046d5), `landed:` note, result.json.
