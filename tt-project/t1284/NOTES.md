# Task 1284: land the 8-bit chunk-join fade fix (pick A of message id 2966)

The one notes file of this task. Read it alone after a compact. Times PST.

## State (updated at each step)
- Step 1 (cherry-pick, review notes, CPU tests): DONE 12-03 17:16.
  - Branch ttp/t1284-land-on-ltx-rt-the-8-bit-chunk-join-fade, head 323246dd7e5eb8398bf6fdeaaacec4bfb13a671c:
    one code commit on origin/ltx-rt 68ead95632ea (3 files, +85/-41). It is 7a2733604bfa with the review notes:
    (a) blend_clip_frames docstring back to its two lines, (b) the comment line in the spread test dropped,
    (c) lru_cache(maxsize=8) has its reason, (d) int64 draw unchanged, (e) the 1-LSB test moved from
    test_stitch_device_minimax_h3.py into test_temporal_stream_minimax_h3.py (host only).
  - Committed with SKIP=prefer-expect-error,check-models-do-not-import-tests: both hooks fail on lines that
    pre-exist on 68ead95632ea (3 pytest.raises in tests I did not touch; models/tt_dit/tools/diffvae_bench.py:756).
  - Harness repo commit cf2e6b50 (not pushed): checks/h3-host-tests.sh lists test_temporal_stream_minimax_h3.py.
  - Tests (host recipe, through fasth3-cpu): head 32 passed; with the base's module the spread test fails
    (0.4 against 0.02); the base's own file and module 28 passed.
    cmd: H=/home/smarton/fasth3/tt-metal/tt-project/harness; FASTH3_TREE_COMPARISON=$PWD/ttnn/ttnn/comparison.py
    PYTHONPATH=$H/checks:$H/checks/subproc $H/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python
    -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures
    models/tt_dit/tests/models/minimax_h3/test_temporal_stream_minimax_h3.py
- Step 2 (rule, saved decodes): DONE 12-03 17:33.
  - Rule /home/smarton/fasth3/private/flicker-17/join-fix/RULE-JOIN.txt, written 17:20 before any device clip,
    sha256 3e240cbf4c819fef9ff8c68fcce8059545ec83958356df9ba38d73bd184860ef. Never rewritten.
  - rows-saved.txt: joined bytes equal task 1278's join; lossless against the float join: leaves phase 3
    1.058 / 0.997 (+0.061), R17 -0.006; grid 1.059 / 1.002 (+0.057), R17 -0.015; text +0.031. A1 and A2 PASS.
  - Grid patch of the look (fixed before the clip): box 10 at (576, 192, 192), job 366 +0.528 over the float join.
- Step 3 (device clip): chain launched 12-03 17:30, detached as clip1284 (pid 334440; log/rc in run folder 4664).
  - Data folder /home/smarton/fasth3/data/t1284 (tree-323246dd7e5e, dit_cache, jit, frames, cases.json);
    blx04 change 7246 records it (undo: rm -rf of tree, jit, dit_cache; close it at the end).
  - chain1284.sh clip lxh ex4s-n243-f4-a-s44 - 2: waits on pair_ended (task 1280's pair chains ended and none
    of their jobs queued or running), then box health, then submits through t1284/blx04-submit.sh. Cap 2 jobs.
    Files: t1284/clip.{log,state,results,ran,done}, spec-clip.txt. clip.done holds the chain's fail code (0 ok).
  - Clip lands at /home/smarton/fasth3/data/t1284/out/lxh/lxh-ex4s-n243-f4-a-s44.{yuv,rows.npy,json,...}.
  - After the job: cmp rows.npy with job 366's (equal: L.cpu is the float join of the same chunk decodes;
    not equal: CPU decode again from this clip's rows, a copy of t1254/vae17.py stage L, over 2 h, detached).
    Then: harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B t1284/join1284.py
    device /home/smarton/fasth3/data/t1284/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv   (lines B1, B2 -> rows-device.*)
- Step 4 (look, page), step 5 (verdict, push): not started. On pass: -land branch from origin/ltx-rt with the
  one code commit, ttp push --detach, ttp landed --task, note 'landed:', note --to sulphur, superseded 1278.

## Facts for the later steps
- Saved decodes: /home/smarton/fasth3/data/t1254/L/dec (4 CPU decodes of job 366's latents, authors' code, about
  35 min of CPU each); L.cpu = /home/smarton/fasth3/data/t1254/L/cpu.yuv (float join), join.yuv (old 8-bit join).
- Job 366's clip: /home/smarton/fasth3/data/t1205/out/lxh/lxh-ex4s-n243-f4-a-s44.{yuv,rows.npy,json}.
- Task 1278's numbers (saved decodes, new join against float join): phase 3 leaves +0.061, grid +0.057, text
  +0.031; R17 leaves -0.006, grid -0.015. Job 366's device frames: phase 3 +0.267 / +0.305, R17 -0.029 / -0.109.
- Device job templates: tt-project/t1205/{run1205.sh,chain1205.sh,blx04-submit.sh}, driver drive_t1205.py (used
  as it is). Build worktree t1140-land. Tree to copy: /home/smarton/fasth3/data/t1253/tree-68ead95632ea.
- Limit: at most 2 blx04 jobs, 20 box-minutes, TIMEOUT 600, preemptable; submit only after task 1280's pair jobs
  (Mystic pair = blx04 job 543) have ended and none waits.
