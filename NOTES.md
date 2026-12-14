# Task 1814: warm-up for the split recipe with a voice

State at 18:47 PST 12-13 (run 7137).

## Done
- Step 1 (FIRST note sent): the 32.2 s is cold compiles in all five stages of a process built with warmup off
  (1803's driver). Extras over the steady clip: prompt encode +3.6 s, picture + voice encode +4.2 s, denoise +3.0 s,
  sound decode +12.3 s, video decode +1.0 s = 24.1 s.
- Step 2 code in pipeline_minimax_h3.py: key `MINIMAX_H3_WARMUP_SPLIT_VOICE` (value: the served request keys,
  `KEY=VALUE` space-separated), public `warm_split_voice()`, called at the end of `warmup()`. A host that sets its own
  `bucket_ladder` after the load (serving adds 2048-row rungs) calls `pipeline.warm_split_voice()` after that.

## Next
1. CPU test in models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py (with key: stages [2, 0, 2],
   reference kinds audio + 2 anchored pictures; without key or on t2va: nothing). Run on base commit too (self_check).
2. Rebase on origin/ltx-rt (coordinator update 18:45 PST), then device check on yyz2-d30u08 before 20:45 PST 12-13:
   copy 1803's drive1783.py / job1803.sh / stage1803.sh / procs from worktrees/t1803/tt-project/t1803 as t1814 files;
   proc 1 ref2va card with the key in env, warmup=False, `warm_split_voice()` timed before and after served_ladder,
   clips seeds 44/42/43; proc 2 plain t2va v1t. Hashes to match: /home/smarton/fasth3/data/split-voice/out1803/lh2/results.jsonl.
3. checks, slop, ponytail (opus), size check, land branch + `ttp push --detach`, `landed:` note.
4. Note to sulphur as a REPLY: `ttp note --reply 4f8a602a28c8411f ...`; SENT, ROWS notes; obligation o891 receipt.

## State 18:57 PST 12-13 (after step 3, rebased)
- Code + CPU test committed: d539145b41c1 (was c37e97ea3688 before the rebase) on ltx-rt tip 3813ba32da5b.
  Key `MINIMAX_H3_WARMUP_SPLIT_VOICE` = the served request keys, space-separated KEY=VALUE; public method
  `pipeline.warm_split_voice()` (a host that sets its own bucket_ladder after the load calls it after that).
- Tests after rebase: `scratch/pt.sh <test_lowres_steps, test_h3_audio_ccl_preparation, test_decode_order> -q` -> 218 passed.
- Base-commit run for self_check: pipeline file of e0173af8d3b3 + new test ->
  `ImportError: cannot import name 'WARMUP_SPLIT_VOICE_ENV'` (1 error), restored after.
- Next: step 4 device job on yyz2-d30u08 before 20:45 PST (t1814 files under tt-project/t1814/, copies of 1803's
  driver/job with warm_split_voice() timed before and after served_ladder; procs: card ref2va voice seeds 44/42/43
  with no -w clip, plain t2va v1t). Then checks, ponytail, push, reply note to sulphur (--reply 4f8a602a28c8411f).

## State 19:05 PST 12-13 (step 4: device job being sent)

- Land head (origin/ltx-rt 3813ba32da5b + the code commit): branch `land/t1814-split-voice-warmup`, 9d749251aa44. The device check stages this tree.
- Job files: `tt-project/t1814/` (job1814.sh, drive1814.py = 1783's driver + one timed `pipeline.warm_split_voice()` after
  `served_ladder`, job.procs, chain1814.sh, stage1814.sh, go1814.sh). Run copy: `/home/smarton/fasth3/data/split-voice-warmup/run1814/`.
- Launch: `ttp detach go1814 --idle-ok "waits on the yyz2-d30u08 lock" -- /home/smarton/fasth3/data/split-voice-warmup/run1814/go1814.sh`
  (stages under `ttp lock --cpu`, then one job under `ttp lock yyz2-d30u08`; not started after 20:33 PST; box closes for us 20:45 PST).
- Results: `/home/smarton/fasth3/data/split-voice-warmup/out1814/wu1/` (results.jsonl, setup.jsonl `warm_split_voice` record, run.log);
  chain log in `.../chain1814/`.
- Read: warm-up seconds; first clip against clips 2-3 by stage (the first clip encodes its own new pictures and voice: set that
  apart); hashes against 1803's rows (NOTES above / `/home/smarton/fasth3/data/split-voice/out1803/lh2/results.jsonl`).
- Then: ROWS note, fetch + re-check the tip, `ttp checks --target origin/ltx-rt`, slop, ponytail, `ttp push --detach` from the land
  branch, `landed:` note, reply note to sulphur (`ttp note --reply 4f8a602a28c8411f`), SENT note, obligation o891 receipt, result.json.

## State 19:13 PST 12-13 (device job queued; checks and review done)

- Land branch is now `ttp/t1814-warm-up-for-the-split-recipe-with-a-voic-land` (head 9d749251aa44 = origin/ltx-rt 3813ba32da5b
  + the code commit). `ttp checks --target origin/ltx-rt`: 4 checks passed on 9d749251aa44. Ponytail lane: pass, no findings
  (`$TTP_RUN_DIR/ponytail.json` of run 7137; a later run copies or redoes it for its own run folder if the push asks).
  `ttp slop`: models magic +3, long functions +1 (no finding to fix).
- Device job: detached `go1814b` of run 7137 (`.../state/runs/7137/go1814b.{log,rc}`): one hold of the yyz2-d30u08 lock for
  stage + job (queued 19:09 PST with 3 ahead; not started after 20:33 PST, then exit 4). Ledger entry #10154.
- Read it: `python_env/bin/python tt-project/t1814/read1814.py` (exit 0 = all five clips there and every hash equal to 1803's).
  A record's `program_cache_misses` says whether a clip compiled anything (1803's first clip: encoder 70, vae_encode 285,
  denoising 145, audio 206, vae 82; steady: all 0).
- If the job did not run (exit 4 or 75): note `DUE split voice warm-up: <new time and box>` and hand off; never hold the box.
- Push: `git checkout ttp/t1814-warm-up-for-the-split-recipe-with-a-voic-land`, `git fetch origin ltx-rt`; tip still
  3813ba32da5b: `ttp push --detach`. Tip moved: cherry-pick the code commit onto it, redo checks and lane; if only tests moved
  the device check of the models/ code still holds (say so).
