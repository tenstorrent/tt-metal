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
  CORRECTION (run 3489): those two restarts never started (`ttp detach` refused the calls: options must come before
  the job name). No state/runs/3476/*.rc exists.

## Run 3489 (08:47-09:25 PST 11-28; coordinator updates of 08:45 and 09:07 PST)
- Scoring relaunched (only through fasth3-score): vb158r = 13 rows of out/f158/vb4.list (10 text, 3 image), vb243r =
  20 rows of out/f243. rc files: state/runs/3489/vb158r.rc and vb243r.rc (`ttp detach --check <rc>`). Exabox takes
  no scoring job now (bh-glx-120-a06u08 left bh_wan_machines: "no usable node now"), so both lists run on blx04's 4
  shared places behind other tasks' lists: hours. Each list rewrites its summary.txt at its end.
- The disk clean-up of 07:08 PST deleted the converted weights and the kernel cache. Restored on CPU, no device job:
  `bash tt-project/t932/setup932.sh 0df39c0fb75` (weights under data/t932/dit_cache, snapshot data/t932/snap/0df39c0fb);
  kernel cache data/t932/jit = own copy of data/t927/jit.
- e2e on 0df39c0fb75's own code (none had run: jobs 010-031 ran cce7c684ea2 with the variable set): e2e932.sh +
  drive932e.py + chain932e.sh (tp-commit 36f769f1658). Binaries: worktrees/t889 (its ttnn and tt_metal equal the
  commit). Plan t2v:ex1:0:default,t2v:ex1:0:off,fl2v:ex2:0:default at 158 frames; the driver fails a `default` clip
  that reuses no step and an `off` clip that built a cache. Chain chain932e (detached, run 3489): broker job 141,
  submitted 09:07 PST, 600 s preemptable. rc: state/runs/3489/chain932e.rc; results: tt-project/t932/
  chain932-e2e-0df39c0fb-f158.results (.done: 0 ok, 1 failed, 99 device fault); clips and gen_*.json:
  data/t932/e2e/0df39c0fb_f158/ (`complete` = all three passed). Expect about 25 of 49 reused (text; compare with
  out/f158/gen_t2v_ex1_s0_0.06276.json) and 29 of 49 (image); `off` has no cache report.
  After a rebase onto a moved ltx-rt: `setup932.sh <new sha>`, then the same chain with the new sha, only if the
  landing underneath edits a function body this commit edits (coordinator 08:45).
- 6 s look DONE: all 10 over_* and all 10 det_* sheets of private/t932-stepcache-nt/f158 viewed (runs 3470, 3489): no
  seams, blocks, ghosting or broken frames in either arm; the cached clip differs like another seed (pose, logo
  drawing). det_fl2v_ex2_s2 frame 19: the cached arm's shirt is softer (motion), frames 79 and 138 equally sharp.
  Do not view them again.
- Landing rule (coordinator 09:07 PST): on a 6 s pass land 0df39c0fb75 with plain `ttp push` (no --land) after: fetch
  and rebase if origin/ltx-rt moved (task 927's a67dde8fc444: keep both models' entries), the host tests (command in
  the run 3470 section), `ttp checks --target origin/ltx-rt`, the opus lean-code verdict in that run's ponytail.json.
  Refused: hand off needs_review at once with the exact head (review 981 lands it). Then, after the push only,
  `ttp note --to sulphur` (commit + preset). Pass = VBench not worse than off (text and image) + the look (done,
  clean) + audio (level, done) + the e2e above passed.
- 10 s look DONE (all 10 over_* and all 10 det_* sheets of private/t932-stepcache-nt/f243; do not view them again).
  Text (5 clips): clean in both arms, the cached clip keeps nearly the same composition. Image ex1 (s1, s3): clean in
  both arms. Image ex2 (s0, s2, s4): no seams, blocks or ghosting, but the model blurs during the fast camera move in
  both arms (over_fl2v_ex2_s0 frames 144 and 192), and at frame 30 the cached arm is softer on s0 and smeared on s2
  (det_fl2v_ex2_s2 row 1: shirt pattern smeared with the cache, sharp without); s4 is fine.
- Sharpness check (sharp932.py through fasth3-cpu: variance of the luma Laplacian per frame at 672x384; out/f<frames>/
  sharp.txt and sharp.json), cached over uncached, mean over 5 clips [range]:
  6 s: text 0.988 [0.97, 1.01], image 0.981 [0.92, 1.01]; 10th-percentile frame 0.988 and 0.985.
  10 s: text 0.974 [0.95, 1.01], image 0.976 [0.91, 1.09]; 10th-percentile frame 0.979 and 1.017. Image ex2 at 10 s:
  s0 0.91, s2 0.96, s4 0.93; s0's softest frame 15 (frame 195) against 29 (frame 187) uncached.
  So the cached clips are 1-2% softer at 6 s and 2-3% at 10 s on average, up to 9% on one 10 s image clip.
- e2e on 0df39c0fb75 (job 141, text clips): variable unset reused 25 of 49 steps (0.9691 s computed, 0.0332 s reused
  step; the earlier run with the variable set: 25-26); MINIMAX_H3_STEP_CACHE=0 built no cache (47.14 s denoise).
- 10 s: verdict once vb243r.rc exists. Weigh the image ex2 softness above with VBench imaging_quality (image: on
  against off). Pass = its own commit (`get_num_frames(10): 0.06276` in STEP_CACHE_DEFAULT_ON and the test row), its
  own e2e (chain932e.sh <sha> 243 <plan>), landed the same way.
- 10 s image already carries a motion cost (`python3 -I tt-project/t932/sum932.py 243`, motion_ratio = frame-to-frame
  luma difference, cached over uncached): image 0.886 mean (0.734, 0.969, 0.938, 0.882, 0.908), text 0.996
  (0.971-1.017). At 6 s it is 0.99 (image) and 1.00 (text). Task 774's verdict passed 0.06276 with motion level
  (0.995) and did not pass 0.08807 at 0.942. So 10 s image is likely a fail whatever VBench says, 10 s text likely a
  pass. A split verdict needs the default keyed by job kind too (`_step_cache_default` knows file, task and length
  only: add whether the request carries an image), as the 10 s commit with its own e2e; else 10 s stays off.
- vbwatch158 (detached, run 3489; vbwatch932.sh): reports each scored 6 s clip as progress for the obligations while
  vb158r runs; it starts no scoring and ends when vb158r's rc file exists.

## Run 3525 (11:32 PST 11-28): new gate, and the 6 s commit needs a rewrite before it lands

Nothing changed in code or jobs this run (update 11:15 PST: not at a landing step, so the wait goes back as it is).

- New gate (user msg #1532: "A speed gain that makes the background swim does not ship."): no default-on commit is
  pushed until each cell has a background-stability row beside its speed: cache arm against the cache-off run on the
  same seeds, scored with the tool whose one-line usage will be in
  `/home/smarton/fasth3/private/background-stability/TOOL` (not there at 11:32 PST; sheet: `.../index.html`).
  A cell whose cache arm is outside the off run's seed spread, or swims in the look, does not land: report its numbers.
  The two arms' clips: `/home/smarton/fasth3/data/t932/out/f158` (6 s) and `.../out/f243` (10 s), named
  `<t2v|fl2v>_<ex1|ex2>_s<0-4>_<off|0.06276>.mp4`.
  VBench in before TOOL exists: fill the VERDICT, keep the head ready, hand back `waiting` with
  `retry_when: test -e /home/smarton/fasth3/private/background-stability/TOOL || exit 1`.
- Scoring at 11:32 PST: vb158r and vb243r both still running (`ttp detach --check` on their rc in state/runs/3489).
  6 s: 9 of 20 clips have a VB line; 10 s: 1 of 20. Exabox takes no scoring job, so both lists share blx04's 4 places.
- **0df39c0fb75 does not rebase cleanly onto origin/ltx-rt 1422dcc51df.** Task 927's landing 955a0ebe2aa put its own
  default mechanism in the same functions: `policy.MINIMAX_H3_STEP_CACHE_DEFAULTS` (`{latent frames of 6 s: "0.06276"}`),
  `policy.step_cache_default(num_inference_steps, num_latent_frames) -> str`,
  `pipeline._step_cache_threshold(default="")`, `_step_cache_serves()`,
  `_step_cache_default(num_inference_steps, num_latent_frames, *, text_only) -> str` (base model only:
  `type(self) is MiniMaxH3Pipeline and self.transformer_file is None and self.task == "t2va"`; in warm-up it returns the
  table's first value) and `_step_cache(transformer, rung, sequence_length, default="")`.
  So the landing step is a rewrite on that mechanism, not a rebase, and job 141 no longer stands: one new e2e on the
  exact new head (coordinator's rule 10:55 PST: a landing that edits a function body this change edits reruns the job).
  Plan for the rewrite (do it at the landing wake, on the tip of that moment; do not rebase 0df39c0fb75):
  1. `git reset --hard origin/ltx-rt` in the worktree (0df39c0fb75 stays reachable as the patch
     `tt-project/t932/default-on-6s.patch`), then add to `policy.py` a table by transformer-file stem beside 927's,
     e.g. `{"v1n": {video_latent_num_frames(get_num_frames(6)): "0.06276"}}`, and let `step_cache_default` take the stem.
  2. `_step_cache_default`: a file model is served when `Path(self.transformer_file).stem` is in that table (the tip's
     test passes `transformer_file` as a str); v1n takes the default for text and image jobs (both cells measured), the
     base stays text only; ref2va and subclasses stay off. Warm-up: 927 warms the cache for the base; for v1n either
     cover a warm-up in the e2e or leave the warm-up branch to the base (drive932e builds with `warmup=False`).
  3. Tests that fail on the tip: a v1n case in
     `models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py::test_step_cache_default_is_the_base_model_at_its_checked_lengths`
     (keep `default(transformer_file="10Eros-Max.safetensors") == ""`) and in
     `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py`. Record the failing run on the tip for the self-check.
  4. `bash tt-project/t932/setup932.sh <new sha>`, `ttp occupancy blx04 --step test`, device-lint, then
     `ttp detach chain932e --idle-ok "waits on the blx04 broker" -- bash tt-project/t932/chain932e.sh <new sha> 158 t2v:ex1:0:default,t2v:ex1:0:off,fl2v:ex2:0:default`
     (600 s, preemptable; job 141 took 279 s for these three clips).
  5. `ttp checks --target origin/ltx-rt`, opus lean-code verdict on the exact head, size check, `ttp push --detach`.
- Next wake: as in section 'Run 3489', plus the gate above. 10 s unchanged (text likely passes, image likely fails).
- 11:38 PST: the exabox scoring route takes jobs again since 10:57 PST (#986: bh-glx-120-a06u08), but vb158r and vb243r
  had fallen back to blx04's 4 places at 09:13 PST and stay there (2 rows in 2.5 h). Started a second list,
  `tt-project/t932/vb932x.sh` (detached as vb932x, rc in state/runs/3525): the unscored 6 s rows, then the unscored
  10 s rows, each through `fasth3-score --exabox --list`, then the summary. Nothing was stopped: fasth3-score locks each
  row's log, so the lists share the rows. At 11:38 PST the node was busy, so its 6 s part also fell back to blx04's
  places (two lists of ours on 6 s rows now); its 10 s part tries exabox again when it starts.
  6 s rows are complete when vb158r has ended and `/home/smarton/fasth3/data/t932/out/f158/vb4x.done` exists; run
  `python3 -I tt-project/t932/sum932.py 158 > /home/smarton/fasth3/data/t932/out/f158/summary.txt` once more then.
  10 s rows: `ttp detach --check state/runs/3489/vb243r.rc state/runs/3525/vb932x.rc`, then sum932.py 243.
  tt-project/exabox/JOBS.md gets a row per exabox job from the driver: commit it with tp-commit when it shows as modified.

## Run 3538 (12:31-12:55 PST 2026-11-28): 6 s default rewritten on the tip, background rows, e2e job 195

- New head **4d008de8e4b** on a55b182e028 (origin/ltx-rt at 12:35 PST), 48 lines added, 24 removed, 3 files:
  ad66d036ce2 = text cell (nt-6s-text), 4d008de8e4b = image cell (nt-6s-image). The table
  `MINIMAX_H3_STEP_CACHE_DEFAULTS` is keyed by the transformer file's stem (None = base checkpoint, `v1n`);
  `MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS` holds keyframe requests. Off switch `MINIMAX_H3_STEP_CACHE=0` kept.
  The image commit edits lines of the text commit: text can land alone (push ad66d036ce2); image alone needs a rewrite.
  0df39c0fb75 is retired (tag archive/t932-0df39c0fb75).
- Commits need `SKIP=check-models-do-not-import-tests` (hook fails on models/tt_dit/tools/diffvae_bench.py:756, not ours).
- Tests on the head: `test_policy_minimax_h3.py` + `unit/test_minimax_h3_step_cache.py` 176 passed. New rows on their
  base: text rows on a55b182e028 and the image row on ad66d036ce2 both fail `AssertionError: assert '' == '0.06276'`.
- `ttp checks --target origin/ltx-rt` on 4d008de8e4b: rc 0 (state/runs/3538/checks.log). Opus lean-code lane: pass,
  2 nits (unused defaults of `step_cache_default`'s `stem`/`text_only`; image commit depends on the text commit):
  state/runs/3538/ponytail.json. Not fixed: a new sha would void the e2e on the exact head.
- Background rows (`bash tt-project/t932/bg932.sh`, rows /home/smarton/fasth3/data/t932/out/bg/rows.jsonl, per cell
  cells.json, sheet /home/smarton/fasth3/private/t932-stepcache-nt/background.html, pictures bg/):

| cell | clip s off -> cache | pairs | swim_mean off / cache (ratio) | off seed spread | swim_p95 off / cache (ratio) | off seed spread | background |
|---|---|---|---|---|---|---|---|
| nt-6s-text | 48.80 -> 25.20 | 5/5 | 0.132 / 0.144 (1.09) | 0.096 | 0.624 / 0.723 (1.16) | 0.413 | holds |
| nt-6s-image | 56.28 -> 25.00 | 5/5 | 1.041 / 1.126 (1.08) | 0.411 | 2.535 / 2.647 (1.04) | 0.584 | holds |
| nt-10s-text | 86.89 -> 46.32 | 5/5 | 0.106 / 0.112 (1.06) | 0.076 | 0.446 / 0.469 (1.05) | 0.197 | holds |
| nt-10s-image | 96.10 -> 43.93 | 4/5 | 1.336 / 1.346 (1.01) | 0.844 | 3.578 / 3.994 (1.12) | 2.001 | holds |

Background stability (tt-project/t990/bgstab.py, px a frame on the static textured background; cache off = dense arm against MINIMAX_H3_STEP_CACHE=0.06276, same seeds, 5 pairs a cell). Seed spread: standard deviation of the off arm over its seeds. Rule: a cell swims when the cache arm's mean is above the off arm's by more than that spread (on swim_mean or swim_p95). nt-10s-image: seed 2 has no textured static background in either arm and is not scored. Largest single-seed ratios: nt-6s-text s2 1.58 (0.066 -> 0.104 px), nt-10s-text s0 1.48 (0.034 -> 0.050 px): both under 0.11 px.

- e2e on the exact head: `ttp detach chain932e ... chain932e.sh 4d008de8e4b 158 t2v:ex1:0:default,t2v:ex1:0:off,fl2v:ex2:0:default,fl2v:ex2:0:off`,
  blx04 broker job 195 (submitted 12:44 PST, 600 s limit, preemptable). drive932e.py now runs the pipeline's own
  `warmup()` first in each process (gen_warmup.json): on the two 6 s rungs (48896 text, 52736 image) at 158 frames,
  with the other 72 rungs, the prompt encoder's warm, the low-res default clips and the decode warms left out (they do
  not fit 600 s). A warm-up failure is recorded (`error`) and the clips still run. Out:
  /home/smarton/fasth3/data/t932/e2e/4d008de8e_f158/; chain result tt-project/t932/chain932-e2e-4d008de8e-f158.{results,done}.
- VBench at 12:50 PST: 6 s image rows 4/5 cache, 3/5 off; 6 s text 2/5 cache, 1/5 off (vb158r, vb243r, vb932x all running).
- Next wake:
  1. `cat tt-project/t932/chain932-e2e-4d008de8e-f158.done` (0 = ok). Read gen_*.json: gen_warmup.json has no `error`
     and `caches` with F1B0_R0.06276; default arms `reused` > 0; off arms `report` null. Reconcile per-step x steps +
     stages against the wall. A failed job: quote the last 20 lines and first error line of run.log.
  2. `python3 -I tt-project/t932/sum932.py 158 > /home/smarton/fasth3/data/t932/out/f158/summary.txt`; per cell VBench not
     worse than the off arm (look: done, clean at 6 s; background: holds, table above).
  3. A cell with all three lands: `git fetch origin ltx-rt`; if the tip moved, `git rebase origin/ltx-rt` + the two test
     files again (a tip commit touching the step-cache default code voids the e2e: run the chain again on the new sha).
     `ttp push --detach` (both) or push only ad66d036ce2 (text alone). Then `ttp note "landed: <sha> ..."`,
     `ttp note --to sulphur` (commit, cells, seconds 48.80->25.20 s text, 56.28->25.00 s image, off switch
     MINIMAX_H3_STEP_CACHE=0), `bin/fasth3-gap-row` if a row in bin/fasth3-rows-owners.json is ours.
  4. 10 s: `ttp detach --check state/runs/3489/vb243r.rc state/runs/3525/vb932x.rc`, `sum932.py 243`. Background holds on
     both; text likely holds (needs its own default commit and a 10 s e2e), image look is softer on s0, s2 (likely fails).

## Run 3560 (16:10-17:15 PST 2026-11-28): job 195's cause, heads on the tip, camera-motion pairs running

- Job 195 (old head 4d008de8e4b) timed out at 600 s with no clip: the pipeline's `warmup()` ran its audio-length warm
  (12 lengths, about 63 s each on a cold kernel cache). drive932e.py now warms with `trace_audio` off and
  `MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1`, only on the rungs its plan uses (6 s: 48896 text, up to 52736 image; 10 s:
  73728 text, up to 79872 image). Job 229's warm-up took 16.3 s with the cache on (gen_warmup.json: F1B0_R0.06276).
- ltx-rt moved to 82a371afa76 (Mystic Full's table, keyed by the safetensors header digest). The 6 s default is
  rewritten on it, one commit a cell (old head archived as tag archive/t932-4d008de8e4b):
  d67148c1091 6 s text (5 lines) <- 4625c3e968c 6 s image <- df93981487e 10 s text (new this run). 176 CPU tests pass
  on each (`ttp clip -- /tmp/t932-test.sh`). Digest: EROS_MAX_V1_NON_TURBO = df4ddb87...b4d1d4. Snapshots under
  /home/smarton/fasth3/data/t932/snap/{d67148c10,4625c3e96,df9398148}. Commits need SKIP=check-models-do-not-import-tests.
- Camera-motion check (13:50 PST update): `chain932cam.sh <text|image|text10|image10> <commit> [wait-for file]` =
  5 pairs (cam1 = pan seeds 0, 2, 4; cam2 = tracking seeds 1, 3), MINIMAX_H3_STEP_CACHE=0 against the variable
  unset, through chain932e.sh (600 s preemptable broker jobs), then bgstab.py rows (bg.jsonl), cam932.py's table
  (summary.txt) and post932.sh sheets. Cases /home/smarton/fasth3/data/t932/cases-cam (image = start-frame jobs).
  Detached from run 3560, in this order (each waits for the one before's tt-project/t932/cam932-<cell>.end):
  | cell | commit | out folder | sheets | rc file |
  | text | d67148c1091 | data/t932/e2e/d67148c10_f158 | private/t932-stepcache-nt/cam-text | state/runs/3560/cam932text.rc |
  | image | 4625c3e968c | data/t932/e2e/4625c3e96_f158 | .../cam-image | state/runs/3560/cam932image.rc |
  | text10 | df93981487e | data/t932/e2e/df9398148_f243 | .../cam-text10 | state/runs/3560/cam932text10.rc |
- 10 s VBench is complete (out/f243/summary.txt), level on both cells: text 0.9503/0.9624/0.9949/0.7510 off ->
  0.9521/0.9640/0.9948/0.7523; image 0.8328/0.8999/0.9878/0.7287 -> 0.8357/0.9001/0.9884/0.7253 (subject, background,
  motion smoothness, imaging). 10 s image: motion ratio 0.886 [0.73, 0.97] and the softer look on s0, s2: no default
  commit written for it; it stays on full steps unless a camera-motion row and a new look say otherwise.
- Older 6 s image pairs with camera motion (first+last-frame jobs, threshold 0.06276), rescored with the current
  tool, out/bg/own6i.jsonl: own-mask ratios ex2 s0 0.93, s2 1.23, s4 1.11 (off arm seed-to-seed SD/mean 0.56, so none
  is outside by ratio); s0 keeps 0.67 of the off arm's static share (flag under 0.7). Look at
  private/t932-stepcache-nt/bg/look_fl2v_ex2_s0.jpg (off above cache, frames 20/60/100/140): same scene and layout,
  sea, island and posts steady in both, no swim seen. The flag is not confirmed by the look.
- Rule (private/background-stability/TOOL, t990/sheet990.py): a pair counts when both cameras move 0.5 px a frame or
  more and within 3x of each other; a pair is flagged when ratio_own - 1 > 2 x the off arm's seed-to-seed SD/mean or
  the arm keeps under 0.7 of the off arm's static share; a cell swims only when the look shows it, or its mean
  ratio over 5+ pairs is outside 1 + 2 cv / sqrt(n) and the look does not contradict it. Every flagged pair gets a look.
- Judging a cell (each commit lands alone, in the order above):
  1. `cat <out>/summary.txt`; `grep -c 'step cache: reused' <out>/run.log`; every gen_*_default.json has reused > 0
     and every gen_*_off.json report null (the driver's _check stops the job otherwise); `<out>/complete` exists.
  2. Counting pairs (cam_px >= 0.5 both arms): own-mask ratio against the rule; look at over_*/det_* and
     bgstab/*.swim.jpg of the sheets folder, every flagged pair first.
  3. Pass: land that commit alone. `git fetch origin ltx-rt`; branch at the commit; `git diff --numstat
     origin/ltx-rt...<commit>` (5, 33, 41 added lines for the three); `ttp push --detach`; `ttp note "landed: <sha> ..."`;
     `ttp note --to sulphur` (sha, cell, clip seconds, off switch MINIMAX_H3_STEP_CACHE=0, ends [Authored by AI]);
     `bin/fasth3-gap-row` if a row is ours; `ttp obligation progress o174|o93`.
     Fail: the cell stays on full steps, reported with its numbers; a later commit is rebased past the failed one
     (its test hunk conflicts: keep the passing cells' assertions) and its default-path clip is run again on the new sha.

## Run 3560, 17:20 PST 11-28: 6 s text cell judged on camera-motion pairs: holds, pushed alone

- blx04 job 229 on d67148c1091 (17:00-17:09 PST, exit 0, all 10 clips, default arm = the variable unset): 5 lines
  'step cache: reused' (23, 23, 23, 23, 22 of 49). Steady clips: off 48.45 s (48.36-48.53), default 27.42 s
  (27.16-28.12); computed step 0.965 s, reused step 0.034 s. Camera prompts reuse 22-23 steps, still prompts 25-26.
- Background rows (data/t932/e2e/d67148c10_f158/summary.txt, bg.jsonl), all 5 pairs count (camera 9-18 px a frame):
  | pair | cam off/on px | static share off/on (kept) | swim off -> on | full-steps mask | own mask |
  | t2v_cam1_s0 (pan) | 13.1 / 13.4 | 0.692 / 0.554 (0.80) | 4.559 -> 5.824 | 1.277 | 1.198 |
  | t2v_cam1_s2 (pan) | 9.1 / 9.1 | 0.823 / 0.825 (1.00) | 0.071 -> 0.069 | 0.961 | 0.965 |
  | t2v_cam1_s4 (pan) | 13.6 / 13.4 | 0.546 / 0.696 (1.27) | 1.996 -> 2.311 | 1.157 | 1.198 |
  | t2v_cam2_s1 (tracking) | 17.7 / 17.4 | 0.103 / 0.119 (1.16) | 0.324 -> 0.323 | 0.997 | 4.062 |
  | t2v_cam2_s3 (tracking) | 13.3 / 13.2 | 0.195 / 0.202 (1.04) | 0.375 -> 0.395 | 1.053 | 1.117 |
  Own-mask ratio: median 1.198, mean 1.708 (1.12 without cam2_s1); off arm seed-to-seed SD/mean 1.29 over the two
  prompts, so the cell's mean is inside 1 + 2 cv / sqrt(5) = 2.15. Static share kept 0.80 or more in every pair.
- One flagged pair, t2v_cam2_s1 (own mask x4.06), looked at and not confirmed: in the full-steps mask the default
  arm equals full steps (x0.997, p95 1.67 -> 1.45). Scored alone (cam-text/own/), the default clip's own mask takes
  in a strip at the top edge that the stall awnings cross in the last third (their depth differs from the wall's, and
  one homography fits one plane): its residual is 0.1-0.3 px a frame for pairs 4-53, as full steps, and rises only
  from pair 54 on, when the awnings enter. The x-t pictures (cam-text/xt_*.png, tt-project/t932/xt932.py: one picture
  row over time, off beside default) show the brick wall as straight lines to the end in both arms.
- Look (over_*, det_*, xt_* of all pairs): same scenes, sharpness and detail level in both arms, pans and tracking
  lines smooth in both, no background motion that full steps lacks. Verdict: the 6 s text cell holds.
- Landing: branch reset to d67148c1091 (5 added lines; the other commits on t932-keep-image6, t932-keep-text10);
  origin/ltx-rt tip 82a371afa76 unchanged; `ttp checks --target origin/ltx-rt` rc 0 (4 checks); lean-code lane
  (opus, fresh context) pass on all three heads, state/runs/3560/ponytail.json names d67148c1091; `ttp push --detach`
  17:18 PST, marker state/pushes/t932-20261129-011818-2634182.json.
- Landed 17:21 PST 11-28: d67148c1091 is origin/ltx-rt's tip (`ttp push --result` said pushed; fetch confirmed).
  Notes sent: `landed:`, sulphur (inbox id 2e57d76fe839ef68: sha, clip times, off switch), progress on o174 and o93.

## Left after the 6 s text landing (17:22 PST 11-28)

- 6 s image (4625c3e968c, branch t932-keep-image6, sits directly on d67148c1091): job 231 ended on its time budget
  with 9 of 10 clips (i2v_cam1_s4_off missing); chain `cam932image` resubmits for the last clip, then writes
  bg.jsonl, summary.txt and the sheets (private/t932-stepcache-nt/cam-image) and `cam932-image.end`.
  Judge: `cat data/t932/e2e/4625c3e96_f158/summary.txt`; 5 'reused' lines; rows against the rule; look at over_*,
  det_*, bgstab/*.swim.jpg; x-t pictures with `fasth3-cpu python_env/bin/python tt-project/t932/xt932.py <sheets dir>
  <label> <off.mp4> <default.mp4>`; a flagged pair also gets `bgstab.py --one` on each clip. Mystic Full's image cell
  failed on a static sign that doubled during a camera move: look for doubled or ghosted static objects.
  Pass: in the worktree `git reset --hard t932-keep-image6` (a fast-forward of the landed head), fetch and confirm
  the tip is still d67148c1091 (else rebase, and re-run a default-path job if a function body both edit),
  `ttp checks --target origin/ltx-rt`, write ponytail.json for 4625c3e968cb6ee0e14c381cc677a1431b8c7c10 (the lane
  passed that sha in run 3560; a rebased sha needs a new lane run), `ttp push --detach`, then the landed note, the
  sulphur note and the obligations. Fail: image jobs stay on full steps; report the numbers.
- 10 s text (df93981487e, branch t932-keep-text10, on the image commit): chain `cam932text10` starts when
  `cam932-image.end` exists; out data/t932/e2e/df9398148_f243, sheets cam-text10; needs more than one 600 s job.
  Mystic Full's 10 s text failed on camera motion (softer pans, a ghosted figure): look hard. If it passes and the
  image commit did not land, rebase it onto the tip without the image commit (its test hunk conflicts: keep the
  passing cells' assertions), re-run the host tests, the lean-code lane and one default-path job on the new sha.
- 10 s image: no commit; stays on full steps (96.10 -> 43.93 s, 2 of 5 clips softer, motion ratio 0.886).

## Run 3568, 17:50 PST 11-28: 6 s image cell judged on camera-motion pairs: holds, landed as cc5324750d4

- blx04 jobs 231 and 235 on 4625c3e968c (default arm = the variable unset): 5 lines 'step cache: reused 23 of 49
  steps'. Steady clips: off 53.69 s (53.60-53.80, n=3), default 30.32 s (30.12-30.51, n=4); computed step about
  1.07 s, reused step 0.036 s. Reconcile (default): 26 x 1.07 + 23 x 0.036 = 28.65 s of 28.87 s denoising (0.22 s
  set-up and scheduler); encoder 0.4, start-frame encode 0.06, audio 0.05, VAE decode 0.82 = 1.33 s; sum 30.2 s
  against 30.23 s wall.
- Background rows (data/t932/e2e/4625c3e96_f158/summary.txt), start-frame jobs, all 5 pairs count (16-20 px a frame):
  | pair | cam off/on px | static share off/on (kept) | swim off -> on | own mask |
  | i2v_cam1_s0 (pan) | 20.06 / 19.95 | 0.265 / 0.373 (1.41) | 2.870 -> 2.494 | 0.921 |
  | i2v_cam1_s2 (pan) | 16.40 / 16.38 | 0.558 / 0.553 (0.99) | 0.795 -> 0.854 | 1.057 |
  | i2v_cam1_s4 (pan) | 18.70 / 18.69 | 0.799 / 0.797 (1.00) | 0.251 -> 0.243 | 0.960 |
  | i2v_cam2_s1 (tracking) | 17.83 / 17.93 | 0.082 / 0.082 (1.00) | 1.825 -> 1.814 | 0.981 |
  | i2v_cam2_s3 (tracking) | 16.61 / 16.67 | 0.170 / 0.170 (1.00) | 0.376 -> 0.417 | 1.078 |
  swim_mean 1.223 -> 1.164 (x0.95); own-mask ratio mean 0.999, max 1.078; off arm seed-to-seed SD/mean 0.91. No
  flagged pair.
- Look (over_* of all 5, det_* of cam1_s0 and cam1_s4, xt_* of cam1_s2 and cam2_s3 in private/t932-stepcache-nt/cam-image): same
  scenes and detail in both arms; signs and the post box single and steady; no doubled or ghosted static object (the
  Mystic Full image failure); x-t lines smooth in both. Verdict: the 6 s image cell holds. VERDICT.txt has the row.
- Landing: origin/ltx-rt had moved to bfbf5d7663d (#997's two Mystic Sol table rows: 2 lines in SOL_DEFAULT_ON_REF and
  its test file; no function body of ours). Cherry-picked clean as cc5324750d42e239043fc7df5e5e49e2c47af93c (29 added
  lines); 176 host tests pass; the new test fails on base code (no MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS); `ttp checks
  --target origin/ltx-rt` rc 0 (4 checks); lean-code lane (opus, fresh context) pass, state/runs/3568/ponytail.json.
  `ttp push --detach` 17:43 PST; landed 17:44 PST (`ttp push --result`: pushed; fetch shows it as the tip).
  Notes sent: `landed:`, sulphur (inbox id fafcf16bd3d4a858), progress on o174 and o93. No gap-table row is ours
  (harness/bin/fasth3-rows-owners.json names no row for #932).
- Update msg #1574 (17:44 PST): Turbo low-res, HyperFlow low-res, a possible Mystic re-fuse at 0.25. Nothing of it
  changes this task (the Non-Turbo defaults are keyed to the Non-Turbo file's digest).

## Left after the 6 s image landing (17:50 PST 11-28)

- 10 s text: the commit is rebased onto the landed head as ffa5ca165cdd98e4fb3f8f0573bcf51d4a689fe5 (branch
  t932-keep-text10b; clean cherry-pick of df93981487e, 11 added lines, 176 host tests pass). The camera-motion chain
  `cam932text10` runs on df93981487e (same code under it, the rebase moved only neighbouring table and test lines):
  log tt-project/t932/cam932-text10.log and chain932-e2e-df9398148-f243.log, out data/t932/e2e/df9398148_f243, sheets
  private/t932-stepcache-nt/cam-text10, rc state/runs/3560/cam932text10.rc. Since 17:34 PST its submits are refused
  ("blx04 known outage ... Harness-only hold on new sulphur device submissions ... tt-buddy's idle-gated broker
  update"); chain932e.sh retries once a minute up to 1000 times, so it starts by itself when the hold lifts.
  When the rc exists: judge as in 'Judging a cell' (5 'reused' lines; rows against the rule; look at over_*, det_*,
  bgstab/, x-t; Mystic Full's 10 s text failed on softer pans and a ghosted figure: look hard).
  Pass: `git fetch origin ltx-rt`; if the tip is still cc5324750d4 land ffa5ca165cd, else cherry-pick it onto the tip;
  `ttp checks --target origin/ltx-rt`, a lane run on the exact head (ponytail.json), `ttp push --detach`, landed note,
  sulphur note, obligations. Fail: 10 s text stays on full steps, reported with numbers.
- 10 s image: no commit; stays on full steps (96.10 -> 43.93 s, 2 of 5 clips softer, motion ratio 0.886).

## Run 3579 (18:25-19:20 PST 11-28): 10 s text cell: all gates passed but the camera VBench rows; land932.sh ends it

- Camera-motion job `cam932text10` ended rc 0 on df93981487e (data/t932/e2e/df9398148_f243): 5 lines 'step cache: reused
  21 of 49 steps'; off 86.47 s -> default 51.28 s; computed step 1.729 s, reused step 0.049 s. Reconcile: 28 x 1.729 +
  21 x 0.049 = 49.4 s of 49.65 s denoise, + 1.56 s other stages = 51.2 s against 51.28 s wall.
- Background row: 5 of 5 pairs count (camera 12.6-21.7 px a frame); swim_mean 0.743 -> 0.580; own-mask ratio mean 0.920,
  max 1.029; static share kept 1.00-1.14; no flagged pair. Holds.
- Look (sheets private/t932-stepcache-nt/cam-text10, 15 full-resolution frame pairs and 5 x-t pictures in its look/,
  made by tt-project/t932/late932.py and xt932.py): no doubled or ghosted figure in either arm; the default arm is
  slightly softer in cam1_s0's pan frames f155 and f200 and in cam1_s4 f156 upper left. Gradient sharpness 0.995
  (Mystic Full's failing 10 s text cell: 0.990), Laplacian sharpness 0.967. Written up in VERDICT.txt, section
  'Camera-motion pairs, 10 s text'.
- Landing head: 97f57a50f212e926ae8afd1f91a2b1d33f752943 on origin/ltx-rt 2a13c065d65 (clean cherry-pick; the 9 commits
  since cc5324750d4 touch no step-cache table, `step_cache_default` or its test, so the device evidence stands by the
  coordinator's 18:25 PST update). 11 added lines. 176 host tests pass; the new assertions fail on base
  (`assert {47: '0.06276'} == {47: '0.06276', 72: '0.06276'}`); `ttp checks --target origin/ltx-rt` rc 0 (4 checks,
  state/runs/3579/checks.log); lean-code lane (opus, fresh context) pass, no findings, state/runs/3579/ponytail.json.
- Open: VBench on the 10 camera clips (three fast dimensions), scoring job `vbcam10` (rc state/runs/3579/vbcam10.rc,
  rows data/t932/e2e/df9398148_f243/vb/*.log). At 19:10 PST it waited for one of blx04's 4 scoring places (task 979's
  three batches and task 927's clip held them; exabox route not usable). About 4 min a clip once it has a place.
- Rule for those rows, fixed at 19:10 PST before any existed: tt-project/t932/gate932.py (pass: mean imaging delta at or
  over -0.005, no pair under -0.03, subject and background means at or over -0.005; fail: mean imaging at or under
  -0.010, or under -0.005 and lower on all five, or a consistency mean under -0.010; else borderline, a run judges).
  Check of the rule on the still-prompt rows (out/f243/vb): mean imaging -0.0011 over 10 pairs, pair spread 0.006: pass.
- `land932` (tt-project/t932/land932.sh, detached from run 3579 at 19:12 PST; log state/runs/3579/land932.log, rc
  state/runs/3579/land932.rc, its own record /home/smarton/fasth3/data/t932/land932.out): waits for vbcam10.rc, runs
  the gate, on GATE PASS with ltx-rt's tip still 2a13c065d65 pushes the head (`ttp push --detach`), then sends the
  landed note and the sulphur note. At 21:30 PST with rows still missing it notes that 22:00 PST is missed.
  Exit 0 = landed ('LANDED <sha>' in land932.out) or GATE FAIL recorded ('FAILED', the cell stays on full steps);
  3 = ltx-rt moved; 4 = borderline rows; 5 = push refused; 6 = scoring failed or late.

## Next step (the wake after land932 ends)
1. `cat /home/smarton/fasth3/data/t932/land932.out` (pair rows, MEAN, GATE, LANDED or STOP).
2. LANDED: check `git -C tt-project/worktrees/t932 fetch origin ltx-rt` shows the commit; add the VBench camera row
   and 'holds, on by default: <sha>' to VERDICT.txt's 10 s text section; `ttp obligation progress` on o93 and receipt
   on o174 (all 4 cells settled: 3 on by default, 10 s image on full steps); result.json `done`, outcome landed.
   The two notes were sent by the script (check 'notes sent'; send a missing one).
3. FAILED (gate fail): VERDICT.txt gets the row and 'does not hold'; cells settled (2 on, 2 on full steps); result
   `done`, the 10 s text lever rejected with its numbers.
4. STOP 3 (tip moved): this needs a standard run: cherry-pick 97f57a50f21 onto the tip (check no step-cache line
   moved), 176 host tests, `ttp checks --target origin/ltx-rt`, a new opus lane run for the new sha (ponytail.json in
   that run's folder), `ttp push --detach`, landed note, sulphur note (texts in land932.sh).
5. STOP 4 (borderline): a standard run looks at the lowest pairs' clips again (late932.py frames) and judges.
6. STOP 5 or 6: read the last lines of land932.out and of state/runs/3579/vbcam10.log; a failed scoring row is rescored
   with `fasth3-score --list data/t932/e2e/df9398148_f243/vbcam.list` (finished rows are skipped), then
   `ttp detach --step none --idle-ok "..." land932b -- bash tt-project/t932/land932.sh <head>` from a run whose folder
   holds ponytail.json for the head (copy state/runs/3579/ponytail.json, unedited, while the head is unchanged).
7. The chat answer (result.json `message`) for LANDED and FAILED is written out in tt-project/t932/final-message.md:
   fill its <...> from land932.out. result.json fields: copy the shape of state/runs/3579/result.json (cells, table,
   reconcile, gap, background, verdict, self_check, tried, metrics, followups).

## Run 3587 (20:23-20:45 PST 11-28): 10 s text cell fails its camera VBench rows; task settled
- land932 ended rc 0 with 'FAILED' at 20:23 PST (/home/smarton/fasth3/data/t932/land932.out). All 10 camera clips scored
  (vbcam10 rc 0). Full steps -> default, mean of 5 pairs: imaging 0.5395 -> 0.5179 (-0.0216; lower on 4 of 5, worst
  -0.0398), subject 0.8285 -> 0.8297, background 0.8972 -> 0.8980. GATE FAIL (mean imaging at or under -0.010).
  gate932.py re-run on the stored rows gives the same lines.
- Verdict: nt-10s-text does not hold (softer on camera-motion clips: seen in the look on cam1_s0 and cam1_s4, confirmed
  by VBench imaging). 10 s text jobs stay on full steps. Nothing was pushed: 97f57a50f21 is not on origin/ltx-rt
  (tip d80644b84b6).
- Final cells: 6 s text on (d67148c1091), 6 s image on (cc5324750d4), 10 s text and 10 s image on full steps.
  VERDICT.txt has a FINAL block at the top, the still-prompt VBench rows of all four cells and the 10 s text camera
  rows (the copy before this run: /home/smarton/fasth3/data/t932/VERDICT.before-run3587.txt).
- Git: the rejected commit is off the task branch (worktree reset to 2a13c065d65, on ltx-rt). Tags keep the commits
  the device jobs ran on: archive/t932-97f57a50f21 (10 s text, final pick), archive/t932-ffa5ca165cd,
  archive/t932-df93981487e (10 s text, the job's commit), archive/t932-4625c3e968c (6 s image, the job's commit).
  Branches t932-keep-text10, t932-keep-text10b and t932-keep-image6 are deleted.
- Sulphur (read only, ltx_server/h3.py:135 at ed085ab86): OFF_ENV sets MINIMAX_H3_STEP_CACHE=0 only for mode `h3`;
  h3-10eros-max-nt leaves it unset, so the tree's per-length defaults decide there. Serving checkouts
  (~/tt-metal-ltx-rt*, read 20:35 PST) do not hold cc5324750d4 yet: the 6 s defaults are live at sulphur's next flip.
- Not tried: a stricter threshold for the 10 s cells (the order names the careful threshold 0.06276; no time measured
  below it on this model).
- Nothing is left for this task.
