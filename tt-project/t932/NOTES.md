# t932 notes (step cache on 10Eros-Max Non-Turbo) — state at 21:30 PST 11-27

Branch head cce7c684ea2 = step cache 0b096124198 picked onto origin/ltx-rt 006e48b30d3. Worktree holds no code change yet.

## Done
- CPU: the served Non-Turbo path (mode h3-10eros-max-nt: 50 steps, t2va, 1344x768, bucketed and untraced on 4x8) runs the
  cache unchanged. `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py`: 17 passed on cce7c684ea2.
- Default-on change written and tested, saved as `tt-project/t932/default-on-6s.patch` (root, tp-commit fcf66a608ff):
  policy.py table `STEP_CACHE_DEFAULT_ON = {"v1n": {get_num_frames(6): "0.06276"}}`, task t2va only, env wins (`=0` off).
  With it: 26 passed. On the base the 9 new cases fail: `TypeError: MiniMaxH3Pipeline._step_cache() takes 3 positional
  arguments but 4 were given` (`-k test_default_by_checkpoint_and_length`).
- Test command: `B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t772; source /home/smarton/fasth3/tt-metal/python_env/bin/activate;
  export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1;
  ttp clip -- python -m pytest --rootdir=. -q -p no:cacheprovider models/tt_dit/tests/unit/test_minimax_h3_step_cache.py`
- Model card and sources read (TenStrip/10Eros-Max card warns: "No cache or spectrum if doing reference, they cause accuracy
  loss": hence the t2va gate and the first/last-frame check on image jobs).

## Running (both detached from run 3344, they outlive it)
- `chain932b`: `tt-project/t932/chain932.sh` (log `tt-project/t932/chain932.log`, results `chain932.results`, end marker
  `chain932.done`; rc `tt-project/state/runs/3344/chain932b.rc`). 9 broker jobs of at most 600 s: f158 (6 s) first, then
  f243 (10 s). Per length 12 text clips (off, 0.06276 on 5 seeds; 0.08807 on 2 seeds, speed only) and 10 image clips.
  Waiting its turn on blx04 at rank 3 (rank 2 asked by missing-entry note); no job had run at 21:22 PST.
- `post932`: `tt-project/t932/postwait932.sh` (rc `tt-project/state/runs/3344/post932.rc`): when a length's `complete`
  marker exists it runs `post932.sh <frames>` (first pass, reference frames, motion, sheets, served-export audio and
  speech), `fasth3-score --list <out>/vb.list` and `sum932.py`, then touches `<out>/post.done`.
- Clips: `/home/smarton/fasth3/data/t932/out/f158` and `f243`. Sheets: `/home/smarton/fasth3/private/t932-stepcache-nt/f<frames>/`.

## Next step
1. `cat /home/smarton/fasth3/data/t932/out/f158/summary.txt` (or `python3 -I tt-project/t932/sum932.py 158`), `audio.json`,
   `ref.txt`; look at `over_*.png` and `det_*.png`; write `/home/smarton/fasth3/private/t932-stepcache-nt/VERDICT.txt`
   in the shape of `/home/smarton/fasth3/private/t774-stepcache/VERDICT.txt`.
2. A length that passes: `git apply tt-project/t932/default-on-6s.patch` (10 s: one more table entry
   `get_num_frames(10): "0.06276"` and a test row), its own commit, CPU tests, `ttp note --to sulphur` with the preset
   (stem v1n, length, MINIMAX_H3_STEP_CACHE default 0.06276, off switch =0), hand to review.
3. If the chain ended with no job (160 refused tries): relaunch
   `ttp detach chain932c --idle-ok "waits on the blx04 broker" -- bash tt-project/t932/chain932.sh` (it adopts its state file).
4. End: ponytail lane, `ttp slop --diff`, `ttp checks --target origin/ltx-rt`, obligations o174 and o93, result.json.

## Run 3470 (07:28-08:00 PST 11-28)
- Branch rebased onto origin/ltx-rt c4776d4f357 (the step cache landed there as bc3430de84e). One code commit on top:
  0df39c0fb75, default on for v1n at 6 s (policy.STEP_CACHE_DEFAULT_ON, pipeline `_step_cache_default`,
  test_default_by_file_and_clip_length). The old head is tag t932-pre-rebase-0b09. default-on-6s.patch is superseded.
- The default is quietly off for ref2va, 10 s, and traced, dynamic-length or multi-host runs; the variable still raises.
- Host tests (recipe of harness/checks/h3-host-tests.sh): step-cache file 9 passed on head; the new test fails 6 of 6 on
  base sources (TypeError: _step_cache() takes 4 positional arguments but 5 were given); policy file 171 passed.
  `ttp checks --target origin/ltx-rt`: 4 checks passed on 0df39c0fb755. Opus ponytail lane: no findings.
- The commit used SKIP=check-models-do-not-import-tests: that hook fails on models/tt_dit/tools/diffvae_bench.py:756, an
  LTX file outside this change, the same on origin/ltx-rt.
- 6 s VBench: 13 of 20 rows failed at 07:10 PST (task 975's clean-up deleted the VBench environment at 07:08; rebuilt
  07:16). Only those rows are rescored, four dimensions, by tt-project/t932/vb158r.sh, detached as vb158r in run 3470
  (rc: state/runs/3470/vb158r.rc; output out/f158/vb4.out; it rewrites out/f158/summary.txt). Exabox took no job
  ("no usable node now"); the list falls back to blx04's 4 places after 900 s.
- 10 s VBench (five dimensions, driver pid 2559441): on blx04's places since about 07:33 PST, 0 of 20 at 07:53 PST.
- Look at the 6 s sheets: all 10 over_* and det_fl2v_ex1_s1, det_t2v_ex2_s1 viewed. No seams, blur, blocks or ghosting
  in either arm; the cached clip differs from the uncached one as another seed would (pose timing, collage content).
  Still to view: det_fl2v_ex2_s4 (the outfit change back to the vest comes about 30 frames later with the cache and is
  caught mid-way at frame 93) and the other det_* sheets.
- data/t932/dit_cache was deleted by task 975 at 07:08 PST: the next Non-Turbo device job rebuilds it (that one job may
  take 900 s, never more).
- Next, once vb158r.rc exists: read the vbench lines of out/f158/summary.txt (t2v and fl2v, off against 0.06276).
  Pass = VBench not worse than off + the look + audio (audio is level already). Then VERDICT.txt beside the sheets,
  `ttp note --to sulphur` with the preset (v1n, 158 frames, 0.06276, off switch MINIMAX_H3_STEP_CACHE=0, commit, the
  default applies only to untraced fixed-length single-host t2va runs), and hand to review (its e2e: v1n, 6 s, variable
  unset, log line 'step cache: reused N of M steps'). Fail: drop the commit and report the numbers.
- 10 s: judge when out/f243 is scored; a pass is its own commit adding get_num_frames(10) and flipping the test row.

## Run 3476 (after the host reboot of about 07:54 PST 11-28)
- The reboot ended vb158r, the 10 s list and the checks job of run 3470 (checks had passed before it). Restarted in run
  3476: vb158r (6 s, the rows with no VB line) and vb243r (10 s, four dimensions, tt-project/t932/vb243r.sh, a copy of
  vb158r.sh with 243 for 158). rc files: state/runs/3476/vb158r.rc and vb243r.rc. Next steps as in the run 3470 section.
