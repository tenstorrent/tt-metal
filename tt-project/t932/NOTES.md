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
