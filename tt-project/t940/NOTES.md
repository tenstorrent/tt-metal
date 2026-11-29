# t940: step cache on Mystic Full (user msg #1346)

## State at 16:15 PST 11-28 (run 3558, carry): 10 s text cell judged FAIL, not landed. Task finished.

What serves: Mystic Full 6 s text requests reuse steps by default (`e97c7c730c4`, landed 14:34 PST 11-28, 48.65 ->
25.35 s); every other Mystic Full request (6 s image, 10 s text, 10 s image) runs full steps.

10 s text (verdict file `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f243/VERDICT.txt`):
- Still-camera clips are level: 86.70 -> 45.43 s (1.91x), VBench level, background x0.93, PSNR 30.8 dB.
- Camera-motion run of the default path (`out/f243cam`, blx04 jobs 208 and 214, tree of the candidate
  4cba8ac104d7; default clips logged `reused 21 of 49` / `20 of 49`) fails:
  - Flagged pair cam1_s4 (own static share 0.483 -> 0.0): the look (`f243cam/look/t2v_cam1_s4.{crop,full,late}.png`)
    shows the walking woman doubled and smeared at frames 156-172 and smeared window bars in the default arm; dense is
    clean. Whole-frame camera fit fails in 40 of 58 pairs (dense 13): `out/f243cam/look/fit_cam1_s4.txt`.
  - VBench imaging lower on all five camera clips: 0.6593 -> 0.6364 (-0.023; 6 s camera clips -0.002; the 6 s image
    cell failed at -0.012).
  - Only 3 of 5 camera clips can be scored (cam2 has no textured static background at 10 s in either arm), so the
    background row (0.817 -> 0.822, x1.006) is under the 4 counting clips the check asks for.
- Candidate commit is off the branch: `tt-project/t940/default-on-10s.patch`, local tag `t940-10s-text-candidate`.
  Branch head is `e97c7c730c4` (landed), nothing to push.
- Not tried: another threshold for 10 s. The order names the same careful threshold; a retune is new tuning work.
- `tt-project/t940/look940.py`: sharpness ratio of a camera folder and how far a clip's own mask is from its thresholds.

## State at 14:45 PST 11-28 (run 3549, carry): 6 s text default LANDED (e97c7c730c4); 10 s text cell waits on its camera-motion run

Landed: `e97c7c730c4` on origin/ltx-rt at 14:34 PST (d0d559511a56 rebased onto a55b182e028; 4 checks passed, lean
lane pass, slop clean). `landed:` note posted; sulphur told (note 05d3f8c9970ee237).

10 s text cell (candidate commit `4cba8ac104d7a99695a39018ce0e65e55bc69721`, branch head, NOT landed; 5 added lines:
policy lists 10 s for Mystic Full, test asserts it; 210 host tests pass):
- Speed (f243, jobs 186/189): 86.70 s -> 45.43 s a clip (1.91x), 24.4 of 49 steps reused.
- Still-camera background rows (cam 0.01-0.10 px, so not camera-motion evidence): swim 0.112 -> 0.104 px a frame.
- First pass PSNR against dense 29.1-33.7 dB; look at 4 of 5 det sheets: level with dense, content variants only.
- Image pairs at 10 s (bg243, `out/f243/bg_fl2v.jsonl`): swim 0.790 -> 1.144 (x1.45), three of five x1.58-x2.70:
  image jobs keep full steps (the candidate leaves keyframe requests dense).
- VBench of the 20 f243 clips: exabox job 243323 (post940 of run 3513), not back at 14:41 PST. `python3 -I
  tt-project/t940/sum940.py 243` prints it; `bash tt-project/t940/wait940.sh` says when all are scored.
- Running: `chain940cam243` (detached under run 3549: `T940_CAMF=243 T940_CAMC=4cba8ac104d7... chain940cam.sh`),
  rc file `tt-project/state/runs/3549/chain940cam243.rc`. Its first submits were refused by the FastH3 queue limit
  ("two FastH3 jobs already wait on blx04"); it retries every 45 s, up to 160 times a job. It runs the cam1/cam2
  prompts, seeds 0-4, arms `off` and `default` (variable unset) on the tree of 4cba8ac104d7, then bgstab, sheets,
  VBench and `out/f243cam/summary.txt`.

Next step when the chain ends: read `out/f243cam/summary.txt`, `bg.jsonl` (own-mask ratios beside the static share
for pairs at 0.5 px a frame or more), `batch/run.log` (default arm: "step cache: reused N of 49 steps"), the VBench
rows and the sheets; judge by the 6 s rule (swimming only when a look at flagged pairs confirms background motion
dense lacks, or the mean ratio is outside dense's seed spread on 5 or more camera-motion pairs). Pass: slop, `ttp
checks --target origin/ltx-rt --detach`, lean lane on the exact head, `ttp push --detach`, `landed:` note, note to
sulphur, `f243/VERDICT.txt`. Fail: do not land, reset the branch to e97c7c730c4, say why.

## State at 13:58 PST 11-28 (run 3542, fix round 1 judged): camera-motion check PASS, d0d559511a56 handed back to review

Both evidence gaps of review run 3535 are closed on the head itself (blx04 job 197, tree of d0d559511a56, 10 clips):
- Default path on a device: with MINIMAX_H3_STEP_CACHE unset each of the 5 `default` clips logged
  `step cache: reused 22 of 49 steps` (`out/f158cam/batch/run.log` line 487, 13:24:58 PST, is t2v_cam1_s0_default); no
  clip carries `no_report`. (Line 266, "reused 48 of 49", is the driver's own untimed warm clip at threshold 1e9.)
- Camera-motion row beside the speed on record (48.65 s -> 25.35 s, 1.92x; no new speed A/B): background swim, px a
  frame, dense -> default: cam1_s0 0.916 -> 1.101 (x1.20), cam1_s2 0.159 -> 0.175 (x1.10), cam1_s4 2.351 -> 2.015
  (x0.86), cam2_s1 0.398 -> 0.491 (x1.24), cam2_s3 0.404 -> 0.448 (x1.11); all five count (dense cam_px 10.2-47.3);
  mean 0.846 -> 0.846 (x1.000), mean of ratios x1.10.
- By the rule of t990/sheet990.py: the three pan clips (static background 31-80% of the frame) are inside dense's seed
  spread (CV 0.97) and keep their static share. The two tracking-shot clips are outside on the measure (static mask
  12% and 2% of the frame; the default arm keeps 0.40 and 0.0 of it; 2 seeds give no spread) and are cleared by the
  look only.
- VBench level (default / off): subject 0.8837 / 0.8835, background 0.9191 / 0.9174, motion smoothness 0.9742 /
  0.9731, imaging 0.6993 / 0.7017.
- Look (stills, clips not played): all over_/det_ sheets, two swim pictures, own crops at the tool's mask and three
  kymographs (`f158cam/look/` in the private folder): no doubled or smeared sign or edge in the default arm.
- Honest cost: 4 of 5 clips measure 10-24% more residual background motion (0.02-0.19 px a frame), not visible in
  stills; the failing image clip was x1.91 with a doubled sign.
- Clip time in this run (by-product, loaded host): default 28.11 s against dense 48.45 s (1.72x), 22 of 49 reused.
Verdict text: `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f158/VERDICT.txt`, section CAMERA MOTION.
No code change: the head stays d0d559511a56 (checks and lean lane of runs 3532/3535 hold for it). The review lands it
and sends the note to sulphur. Not pushed by this run.

Open: the 10 s cell (mystic_full_10s). `chain940` (detached under run 3513) is still running: jobs 186, 189, 191
done, job 201 submitted 13:31 PST, 15 of 20 clips in `/home/smarton/fasth3/data/t940/out/f243`. It goes to the
`continue:` follow-up: judge it like 6 s, with camera-motion background rows and a default-path run before any default.

## State at 12:50 PST 11-28 (run 3539, fix round 1): camera-motion check of the 6 s text default running; nothing judged

The review of d0d559511a56 (run 3535) found the code right and two evidence gaps: the 6 s text background row was
measured on still-camera clips only (cam_px 0.011-0.063; user msg 1532 asks for static background under camera
motion), and the default path (switch unset, digest lookup on the real file) had not run on a device.

Running: `chain940cam.sh` (detached under run 3539; state/log/results/done files `chain940cam.*` here). It submits
`run940cam.sh` (= `run940.sh 158` with `T940_CAM=1 T940_COMMIT=d0d559511a56 T940_KEY=f158cam`) through
`blx04-submit.sh` (600 s, preemptable) until `/home/smarton/fasth3/data/t940/out/f158cam/complete` exists: the tree
snapshot of the head itself (`tree-d0d559511a56`), Mystic Full as served, t2va, 50 steps, 1344x768, 6 s,
MINIMAX_H3_DYNAMIC_LENGTH=0, untraced. Clips: seeds 0-4 on two camera prompts (`CAM_CASES` in drive_t940.py: cam1 a
slow pan along a street, seeds 0, 2, 4; cam2 a sideways tracking shot, seeds 1, 3), each with arm `off`
(MINIMAX_H3_STEP_CACHE=0) and arm `default` (variable unset). Then in the same chain: `bg.jsonl` (t990/bgstab.py,
pairs off against default), sheets and side-by-side clips under
`/home/smarton/fasth3/private/t940-stepcache-mystic-full/f158cam/`, VBench through fasth3-score (`vb.list`,
`vb/*.log`), and `summary.txt` (cam940.py). No speed table: the speed on record stays 48.65 s -> 25.35 s (1.92x).

Next (the judging wake, once `chain940cam.done` holds 0):
1. Read `out/f158cam/summary.txt`. A clip counts only when its dense cam_px > 0.3; four counting clips are needed.
   Fewer: change the prompt in `CAM_CASES` (new case names, so the kept clips stay), rerun the chain.
2. Quote one `step cache: reused N of M steps` line of a `default` clip from `out/f158cam/batch/run.log`; no
   `default` clip may carry `no_report`.
3. View every over_*/det_* sheet and the bgstab pictures; look at moving frames for ghosting of signs and edges.
4. Verdict by the rule of `f158/VERDICT.txt`. Pass: add the camera-motion row beside the speed there and here, hand
   d0d559511a56 to review. Fail: a new commit takes the Mystic Full row out of MINIMAX_H3_STEP_CACHE_DEFAULTS with
   its test; record the verdict; say so in the hand-off.
The 10 s cell (chain940, f243) stays with the continue follow-up.

## State at 12:25 PST 11-28 (run 3532): 6 s judged, text default-on commit handed to review; 10 s clips being made

- 6 s verdict: `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f158/VERDICT.txt` (speed, reconcile, background
  rows, VBench, look, first pass, audio). Text jobs PASS: 48.65 -> 25.35 s (1.92x), VBench level, look clean, background
  swim 0.082 -> 0.068 px a frame (x0.83). Image jobs FAIL and stay dense: 56.23 -> 24.51 s (2.29x), but a static sign
  ghosts in fl2v_ex1_s3 (background swim x1.91 on it), VBench imaging -0.012 mean.
- Default-on commit: d0d559511a5 on branch ttp/t940-step-cache-on-mystic-full-once-sulphur-a (on origin/ltx-rt 1422dcc51df):
  `policy.MINIMAX_H3_STEP_CACHE_DEFAULTS` gains a weights level keyed by the transformer file's safetensors header
  digest (`policy.EROS_MAX_V1_MYSTIC_FULL`, read through `MiniMaxH3Pipeline._lowres_weights()`), with the 6 s row for
  text-only requests. Off switch MINIMAX_H3_STEP_CACHE=0. `default-on-6s.patch` here is the older draft (keyed by file
  stem, text and image): superseded, do not apply it.
- Checks: `ttp checks --target origin/ltx-rt` passed on that head; the new test fails on the base code (1 failed).
  Ponytail lane (opus): pass after the digest keying; its overlap finding: task 932's unlanded branch (0df39c0fb75)
  adds its own stem-keyed table `policy.STEP_CACHE_DEFAULT_ON` and changes `_step_cache_default`: whichever lands
  second becomes a row of `MINIMAX_H3_STEP_CACHE_DEFAULTS` (and needs the text_only gate per cell for image jobs).
- Background rows: tool usage in `/home/smarton/fasth3/private/background-stability/TOOL` (never create that file);
  pairs files `out/f158/bg_{t2v,fl2v}.pairs` (label, dense clip, cached clip), rows `out/f158/bg_*.jsonl`, pictures
  under the sheet folder's `f158/bgstab/`. `state/runs/3532/bg940.sh` and `bgrows.py` ran and printed them.
- Sulphur was sent the 6 s text preset at 12:16 PST (note 962d4356907a8e87); the landed sha is still to send.
- 10 s: chain940 (detached under run 3513) submitted blx04 job 186 at 12:11 PST after the blx04 pause ended; post940
  (run 3513) scores the clips once all 20 exist. Wake probe: `bash tt-project/t940/wait940.sh`.

### Next (10 s cell, mystic_full_10s)
1. `python3 -I tt-project/t940/sum940.py 243`; post the speed table with `ttp note` (dense, cached, ratio, reused steps,
   reconcile; first-in-job clips left out).
2. Background rows as for 6 s (make `out/f243/bg_*.pairs`, run the TOOL line through `fasth3-cpu`).
3. Look at the sheets under `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f243/`, judge text and image jobs
   apart (VBench not worse than dense, look, background row; audio by its own quality), write `f243/VERDICT.txt`.
4. A passing job kind: add `video_latent_num_frames(get_num_frames(10))` to the `EROS_MAX_V1_MYSTIC_FULL` row (image
   jobs would need the `text_only` gate of `_step_cache_default` made per cell), own commit on the landed 6 s commit,
   test in `test_policy_minimax_h3.py`, `ttp checks --target origin/ltx-rt`, ponytail lane, hand to review.
5. `ttp note --to sulphur`: the 10 s preset when it passes; each commit once landed.

## State at 11:50 PST 11-28 (run 3530): 6 s clips made and being scored; 10 s waits on the blx04 hold; nothing judged
- 6 s (f158): 20 of 20 clips (blx04 jobs 164, 166, 168; chain940.results). Speed table posted by `ttp note` at
  11:31 PST (out/f158/speed.txt): text 48.65 -> 25.35 s (1.92x, 25 of 49 steps reused), image 56.23 -> 24.51 s
  (2.29x, 29.4 of 49 reused). First pass, sheets and served audio are written (post.log rc 0). VBench: exabox Slurm
  job 243232 on bh-glx-120-a06u08 (30 min, 20 clips, started about 11:31 PST by fasth3-score); then summary.txt and
  post.done, which passes wait940.sh.
- 10 s (f243): chain940 retries the f243.1 submit every 46 s; it is refused while FastH3's blx04 device submits are
  on hold (coordinator update 11:15 PST: until 12:15 PST or the end of sulphur's deploy there; exit 75 is the hold,
  not a fault). The chain gives up after 160 tries, about 13:30 PST, and writes `f243 failed`; if so, relaunch both
  unchanged once the hold is over (a `refused` key is submitted again):
  `ttp detach chain940 --idle-ok "waits on the blx04 broker" -- bash tt-project/t940/chain940.sh` and
  `T940_LENGTHS=243 ttp detach post940 --idle-ok "waits on the t940 chain's clips" -- bash tt-project/t940/postwait940.sh`
  (then pass that run's post940.rc to wait940.sh as T940_POST_RC).
- New gate before any landing (spec update 11:15 PST, user msg 1532: "A speed gain that makes the background swim
  does not ship."): no default-on commit goes to review or to ltx-rt until its cell has a background-stability row
  beside its speed, the cache arm against the cache-off clips of the same seeds, scored with the tool whose usage
  line will be in /home/smarton/fasth3/private/background-stability/TOOL (sheet: .../background-stability/index.html).
  At 11:45 PST that folder was empty. At a landing step without the file: keep the commit ready on the branch and
  hand back `waiting` with `retry_when: test -e /home/smarton/fasth3/private/background-stability/TOOL || exit 1`.
  A cell whose background swims in the cache arm stays off and is reported.
- "Next, on wake" below stands, with that gate added to its steps 3 and 4.

## State at 10:55 PST 11-28 (run 3513): device chain running, nothing judged yet
- 10:40 PST: `/home/sulphur/models/v1/v1nm.safetensors` (40222982264 bytes, sha256 df341cb9...37635) and sulphur's
  converted leaf exist. `setup940.sh` done (data/t940: tree-ee7659400135, jit from t959, reflink copy of the leaf;
  blx04 change ledger #6581). Code under test = origin/ltx-rt ee7659400135; binaries worktrees/t889 (equal in ttnn and
  tt_metal). `v1nm` is not in EROS_MAX_TURBO_STEMS and no low-res cell matches 50 steps: the `off` arm is dense.
- `chain940` (detached, run 3513, pid 730250; rc state/runs/3513/chain940.rc) submits 600 s preemptable jobs: 6 s
  line (158 frames, up to 6 jobs), then 10 s (243, up to 9). Rows: `chain940.results`; `chain940.done` = its end
  (0 ok). First job = broker job 164 (10:48 PST): pipeline build 101 s; first dense 6 s clip 48.40 s (denoise 47.30,
  0.9625 s a step, 49 steps). The first three submits were refused (blx04-submit.sh not executable; fixed).
- `post940` (detached, run 3513; rc state/runs/3513/post940.rc) = postwait940.sh: per length, once `complete` (or
  the chain's end): post940.sh (posts the speed table by `ttp note` from speed940.py, first pass, sheets, served
  audio), then `fasth3-score --list out/f<fr>/vb.list` (four dimensions as task 774: subject_consistency,
  background_consistency, motion_smoothness, imaging_quality; about 10 min a clip, 20 clips a length; exabox if it
  takes them, else blx04's 4 shared places: hours), then `summary.txt`, then `out/f<fr>/post.done`.
- Wake probe: `bash tt-project/t940/wait940.sh` (exit 0 once a length is scored and not yet judged, or post940 ended).
- The default-on change is drafted and tested: `default-on-6s.patch` (applies on ee7659400135; the table
  `policy.MINIMAX_H3_STEP_CACHE_DEFAULTS` gets a file-stem level: None = base model, "v1nm" = Mystic Full, text and
  keyframe requests). Test: test_policy_minimax_h3.py::test_step_cache_default_is_the_base_model_at_its_checked_lengths
  passes with it and fails on the base pipeline code (`AssertionError: assert '' == '0.06276'`, line 207). Command:
  `B=tt-project/worktrees/t889; source python_env/bin/activate; LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B
  PYTHONPATH=$PWD:$B/ttnn:$B/tools python -m pytest -c pytest.ini --rootdir=$PWD -p no:cacheprovider -q <test id>`
  (in the worktree). The worktree branch now = origin/ltx-rt ee7659400135, clean (notes live here only).
- Next, on wake (6 s first, do not wait for 10 s):
  1. `cat /home/smarton/fasth3/data/t940/out/f158/speed.txt`; `python3 -I tt-project/t940/sum940.py 158` (means,
     vbench lines; reconcile: computed step x computed + reused step x reused + denoise rest + other stages +
     unassigned = wall). firstpass.txt, ref.txt, motion.txt, audio.json (AUDIO lines in post.log).
  2. Look: over_* and det_* sheets under /home/smarton/fasth3/private/t940-stepcache-mystic-full/f158/ (10 + 10).
  3. Pass (VBench not worse than off for text and image, clean look, audio level and clean in both arms):
     `git apply tt-project/t940/default-on-6s.patch` in the worktree, commit (its own commit), `ttp checks --target
     origin/ltx-rt -- <the test command>`, `ttp slop --diff`, the opus lean-code lane, write VERDICT.txt beside the
     sheets, `ttp note --to sulphur` (preset: v1nm, 158 frames, 0.06276, off switch MINIMAX_H3_STEP_CACHE=0; warm-up
     compiles the cache), hand the head to review (e2e for it: v1nm, 6 s, variable unset, log line 'step cache:
     reused N of M steps'). If only text or only image passes: key the table by request kind too.
     Fail: no commit; report the numbers.
  4. 10 s (f243): the same; a pass adds `video_latent_num_frames(get_num_frames(10))` to the v1nm row, its own commit.
  5. Gap line: the 10 s clip before and after against 3.7 s (NVIDIA's 10 s Turbo clip); `bin/fasth3-gap-row` only if
     a row of bin/fasth3-rows-owners.json is ours.


## State at 05:15 PST 11-28: waiting for sulphur to stage the model on blx04; nothing measured
- Mystic Full = sulphur mode `h3-10eros-max-mystic-nt` (code r4; its `-r2v` twin shares the file), file
  `<model root>/models/v1/v1nm.safetensors` = the MysticXXX LoRA fused at 0.75 into the 10Eros-Max v1.0 Non-Turbo
  build; recipe as the Non-Turbo's: `h3.FULL_STEPS` (50), no guidance argument, 1344x768, task t2va, bucketed,
  untraced, dense ladder; cache root `minimax-h3-v1`. Read in sulphur's `ltx_server/model_codes.py`, `h3.py`,
  `config.py` and `docs/MODEL_BRINGUP.md` (lines 549-555). The mode is in `PICKER_UNLISTED` until its render check
  passes (sulphur task 7351).
- On blx04 the model root is `/home/sulphur`. `/home/sulphur/models/v1/` has v1n, v1t and v1tm only: no
  `v1nm.safetensors`, and no `comfy_pruned_v1nm_*` leaf under `/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/`.
  Bounded finds under ~/models, ~/fasth3/data, /mnt/MLPerf/huggingface and /home/sulphur/models found none.
  `/home/sulphur/models/mystic-h3/v1nm050.safetensors` is the LoRA at 0.50 on an older base (the folder's v1tm075
  is 40222934224 bytes, the served v1tm 40222982784): not the served build, not used. No fuse recipe is in
  sulphur's tree, so no file was built here.
- Asked sulphur: note 6b84e4c600f91e49 (about 05:05 PST, read by its daemon). The task waits on the file, not on a reply.
- No device job, no data folder, no blx04 change yet. The 0.08807 arm of t932 is dropped (the spec asks 0.06276 only).

## Drivers here (ported from t932, with the cache report read from the shared DBCache as t959 does)
`setup940.sh`, `run940.sh <frames>`, `drive_t940.py`, `chain940.sh` (6 s then 10 s, one 600 s preemptable job at a
time through `blx04-submit.sh`), `postwait940.sh` -> `post940.sh`, `fasth3-score --list`, `sum940.py`,
`audio940.py`. Build: worktrees/t889 (equal to origin/ltx-rt c33580b73016 in ttnn and tt_metal). Data:
/home/smarton/fasth3/data/t940. Sheets: /home/smarton/fasth3/private/t940-stepcache-mystic-full/f<frames>/.
Syntax-checked and killscanned only: the driver's first device job is its first real run.

## Next step once `/home/sulphur/models/v1/v1nm.safetensors` exists
1. `git -C /home/smarton/fasth3/tt-metal fetch origin ltx-rt`; if worktrees/t889 still equals origin/ltx-rt in
   ttnn and tt_metal, write its sha12 to `COMMIT.t940` (tp-commit), else keep c33580b73016.
2. `bash tt-project/t940/setup940.sh` (through `fasth3-cpu`); record the data folder:
   `ttp machines change add blx04 "t940 data folder /home/smarton/fasth3/data/t940 (tree snapshot, kernel cache
   copy, clips)" --undo "rm -rf /home/smarton/fasth3/data/t940" --until-probe "<task 940 done>"`.
   Exit 4 = sulphur has no converted leaf yet: either wait for a sulphur worker to load the mode, or put
   `T940_CONVERT=1` before `bash` in the spec's CMD in chain940.sh for the first job (it converts into our folder;
   time unknown, the chain stops a line whose job adds no clip).
3. `ttp detach chain940 --idle-ok "waits on the blx04 broker" -- bash tt-project/t940/chain940.sh` and
   `ttp detach post940 --idle-ok "waits on the t940 chain's clips" -- bash tt-project/t940/postwait940.sh`.
4. Speed table by `ttp note` from `python3 -I tt-project/t940/sum940.py 158 243`; verdict per cell (VBench not worse
   than off, the sheet, audio's own quality after the served export); a passing cell goes on by default in its own
   commit: stem `v1nm` and the cell's length in the step cache's default table (t932's `default-on-6s.patch` adds
   `STEP_CACHE_DEFAULT_ON` in policy.py for `v1n`; reuse the table if 932 or 927 landed it, else the same change),
   with a test that fails on the base, `ttp checks --target origin/ltx-rt`, the ponytail lane, the hand to review,
   then `ttp note --to sulphur` with the preset and the landed commit.
