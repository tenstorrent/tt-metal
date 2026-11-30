# t997: land Sol by default for Mystic text and image 4-step jobs, then the 8-step and Turbo cells that pass (#979 rows 2-7)

Continues #979 (read tt-project/t979/NOTES.md, section 'Run 3555'). Order o93. Push branch ltx-rt. Times PST.

## Run 3562 (from 17:09 PST 11-28)

- Stage A head: 84678d5361b1d440baa2cf4ae11e1be09e70efaf on 82a371afa76 (origin/ltx-rt tip at 17:16), task branch
  `ttp/t997-continue-land-sol-by-default-for-mystic-` (code commits only: b44f745ba50 text 4, 84678d5361b image 4;
  +6/-2 lines). Host tests 254 passed; on the base's policy.py the new rows fail (2 failed: text-4-243, image-4-243).
  `ttp checks --target origin/ltx-rt` rc 0 on 84678d5361b1. Lean-code lane (opus): pass, one note (every keyframe job is
  'image', also last-frame and first-and-last-frame jobs); state/runs/3562/ponytail.json.
- Mystic file as judged: /home/sulphur/models/v1/v1tm.safetensors 40222982784 bytes, 2026-11-26 23:43 UTC (0.75 fuse).
- Stage A device job: blx04 job 233 (17:21 PST), chain `chain997a` (tt-project/t997/chain997.sh a <sha> a; plan
  land-a.plan: default arm on mystic-t2v-10s-4, mystic-i2v-10s-4, mystic-r2v-10s-4, mystic-r2v-10s-8, mystic-t2v-10s-8,
  mystic-i2v-10s-8, one seed each, exported). Output /home/smarton/fasth3/data/t979/out-land-84678d5361b1/.
  Proof: `python_env/bin/python tt-project/t997/proof997.py /home/smarton/fasth3/data/t979/out-land-84678d5361b1
  mystic-t2v-10s-4=sol mystic-i2v-10s-4=sol mystic-r2v-10s-4=sol mystic-r2v-10s-8=dense mystic-t2v-10s-8=dense
  mystic-i2v-10s-8=dense` (sparse forwards and md5 of mp4 and audio against #979's Sol or dense arm; exit 0 = pass).
- Stage B scoring: #979's after979.sh was stopped at 15:53 PST when #979 handed off done (54 score lines left).
  Restarted 17:11 PST detached under run 3562 (`after979`); done when /home/smarton/fasth3/data/t979/post.done exists
  (table post/vbsum.txt). A `done` hand-off stops it again: hand off `waiting` on it while it runs.
- Step 0: sulphur asked (note c0a09fa33e9f5530, delivered) whether F3 serves Mystic 4-step reference jobs with a video
  or audio reference. No answer yet. sulphur's worker.py builds video and audio references (lines 936-942), so a yes
  is likely. Narrowing needs the reference types passed down to `_denoise`: its `condition_spec` holds only
  (modality, rows), where an image and a video reference are both 'video'.
- Stage B plan: per passing cell one commit (table row + test row), the `job_kind` host test (pattern:
  test_trace_release_minimax_h3.py:79), checks, lane, one blx04 job (label b: land-b.plan, land-b.stem), push.
  A Turbo row needs the v1t file: a second model load. One job holds one load: ask the coordinator for a third job or
  land the Turbo row on the Mystic job's proof of the shared code path plus its host test row.
- 17:26 PST: job 233 ended 0 (6 clips, about 5 min of device time). proof997.py: pass, saved as
  /home/smarton/fasth3/data/t979/land-proof-84678d5361b1.txt. No switch set: mystic-t2v-10s-4, mystic-i2v-10s-4 and
  mystic-r2v-10s-4 each ran 1 sparse step (`ddds`; 8.90, 9.28, 9.34 s); mystic-r2v-10s-8, mystic-t2v-10s-8 and
  mystic-i2v-10s-8 ran dense (17.15, 16.56, 17.09 s); mp4 and audio md5 equal to #979's Sol or dense clips of seed 4243.
- 17:27 PST: ltx-rt had moved to d67148c1091 (#932: a Non-Turbo step-cache row in policy.py, +3, and its test line).
  Rebased unchanged (patch ids equal): 62bf0f7aa2d (text 4), bfbf5d7663d7 (image 4). Host tests 254 passed again;
  `ttp checks --target origin/ltx-rt` rerun on bfbf5d7663d7. Job 233 stands for the rebased head: #932's row is keyed
  by the Non-Turbo file and read only for text jobs of a t2va pipeline, none of the six cells. ponytail.json names both
  heads and says the rebased one was not re-reviewed.
- Step 0 design, if sulphur says yes: `_generate_ref2va` knows each reference's kind (`prepared[i].kind`), `_denoise`
  only (modality, rows), where an image and a video are both 'video'. Pass a job kind down through
  `_denoise_and_decode` (e.g. 'reference' when every reference is an image, else a kind with no table row, which runs
  dense), with a host test of that choice. About 10 lines plus the test: smaller than rendering and scoring 2 types x 2
  arms x 3 seeds.

## Run 3562, the rest (it hit the 2-hour limit at 19:10 PST with no hand-off)

- Landed on ltx-rt by 19:00 PST 11-28, posted in the chat and sent to sulphur (do not send again): 16839da04fd (host
  test: each job kind of a denoise to the Sol schedule), ee3128632de (Mystic's defaults by the weights' header digest),
  51b94c605bf (reference 8 steps), 2a13c065d65 (text 8 steps). ('image', 8) stays out.
- Stage B device job: blx04 job 246 on tree 1e1ed224eaea (out-land-1e1ed224eaea/, trace_proof_246.json). That tree
  does not hold f86adf8187f (the last-frame job kind): see run 3584.

## Run 3584 (from 19:43 PST 11-28): the t2va keyframe check

- ad97f99e417 (fasth3-opt): the tracked files run 3562 left modified in the project root.
- Check: Mystic (v1tm, 0.75 fuse) on a t2va pipeline, 4 steps, 1344x768, MINIMAX_H3_DYNAMIC_LENGTH=0, last-frame and
  first+last-frame jobs, arms dense (H3_SOL_ATTN=0) and default (no switch: Sol by the 10eros-max preset, the schedule
  sulphur's Mystic workers set with H3_SOL_ATTN=1), seeds 0-2 = the camera-motion cases of
  /home/smarton/fasth3/data/t979/fixtures-cam/cases.json. Cells t2va-mystic-<last|firstlast>-<10s|6s>-4.
- Chain `chain997k` (chain997.sh k 2a13c065d65121e1f110bc8aba01e83993566208 k10 k6; land-k10.plan, land-k6.plan), tree
  snapshot tree-2a13c065d651, detached 19:47 PST. One job a clip length (k10, then k6), 600 s, preemptable.
  Every submit was refused so far: sulphur holds blx04 for its p1 task #7048 (test hold set 19:38 PST, ends when that
  task closes, at the latest 01:38 PST 11-29). chain997.sh gives up after 160 refusals (2 h), so `keepk.sh` (detached
  as `keepk`) starts it again while no job was submitted, and writes chain997k.end when the jobs are over.
- f86adf8187f: its first device run is job k10 (tree 2a13c065d651 holds it; a t2va pipeline passes `keyframe_anchors`
  through the same code). The ref2va last-frame branch has its host test only: one process is one model load, so no
  ref2va cell can ride in a t2va job.
- After the jobs (both wait for chain997k.end; safe to rerun):
  `postk.sh look` (detached as `postk`): background rows /home/smarton/fasth3/data/t979/k/bg/<cell>.jsonl (bgstab.py),
  PSNR and look images (frames979.py through cellsk.py), report k/post/report.txt, page
  /home/smarton/fasth3/private/sol-mystic-ref-sheet/keyframes/index.html, marker k/post/look.done.
  `postk.sh score` (detached as `scorek`): VBench in 2 of the 4 scoring places, table k/post/vbsum.txt, marker
  k/post/score.done (lines left). Report the measure and the look without waiting for it.
- Next wake: read k/post/report.txt and the images under keyframes/png and keyframes/bg (strips, crops, mask and swim
  pictures); write the look per cell in tt-project/t997/lookk.json ({"result": text, "cells": {cell id: text}}) and
  rerun `python_env/bin/python -I tt-project/t997/reportk.py`. Send the result per kind to sulphur
  (`ttp note --reply 75ebe5128dda482f`, ending `[Authored by AI]`; say the default arm is the path its workers serve).
  A kind that holds: rows on the page, nothing lands. A kind that swims or shows damage (the measure alone decides only
  with a mean ratio over its line on 5 or more counted pairs and a mean difference over 0.1 px a frame; else the look):
  its own small commit on the ltx-rt tip that bounds the t2va default for that kind (v1t and v1tm alike), a host test
  per keyframe kind, `ttp checks --target origin/ltx-rt`, the lean-code lane, `ttp push --detach`, the landed note.
  Code: `_is_sol_dense_step` reads `ref_jobs[job]` only on ref2va; on t2va a keyframe job runs to
  `SOL_DEFAULT_ON[preset]`. `sol_ref_job_kind` names both a last frame and a first+last pair 'last-frame': if only one
  of the two swims, it needs a kind of its own.
- 10Eros-Max Turbo (v1t): same coverage gap. On a t2va pipeline the default goes by the preset, not the file, so
  v1t last-frame and first+last jobs run Sol by default unchecked, as Mystic's did.
- origin/ltx-rt moved to d80644b84b6 (another task: LightX2V image LoFi) at about 19:37 PST; the check stays on
  2a13c065d651 (that commit does not touch Mystic).

## Run 3601 (from 21:55 PST 11-28)

- Keyframe check on the 0.75 fuse (jobs 273 = k10 and 277 = k6, chain997k over): last-frame 10 s 9.25 -> 8.71 s, 6 s
  5.60 -> 5.49 s; first+last 10 s 10.50 -> 9.76 s, 6 s 5.85 -> 5.62 s (dense -> default). 0 of 12 pairs outside the
  background line, no visible difference (lookk.json, page keyframes/index.html). Nothing changed by it. These rows
  are now '0.75 fuse, not served' (below): they decide nothing for serving.
- Landed: 4b3cd3a9569 (Mystic image jobs at 8 steps, Sol by default up to 10 s on ref2va; 17.22 -> 14.72 s at 10 s),
  pushed 22:11 PST 11-28. `landed:` note sent; sulphur told in note 1ff758acca36312b.
- A commit in this worktree fails the hook `check-models-do-not-import-tests` on models/tt_dit/tools/diffvae_bench.py:756
  (an LTX file already on ltx-rt, not ours). As t932 and t979 did: `SKIP=check-models-do-not-import-tests git commit`.

## Mystic 0.25 (user msg #1613, 21:31 PST 11-28: "yes"; coordinator update 22:03 PST; order o225)

- Serving moves to the 0.25 fuse. No further Mystic row runs on v1tm.safetensors (0.75). Rows scored on it stay in the
  tables labelled '0.75 fuse, not served'. The Turbo (v1t) row is not Mystic and stays.
- File: /home/sulphur/models/v1/v1tm025.safetensors (read-only). At 22:25 PST 11-28 still a copy in progress
  (.v1tm025.safetensors.part.3PUn4K, 33.3 of about 40.2 GB, 0.11-0.13 GB a minute: whole at about 23:20 PST).
- Hash read from the copy's header (the header is the file's first bytes):
  f0e1d2f0ad0c04edc35c446b05d48bc69d5c2859ea0768ccd1c35ec7451e7b70. It counts as known only from the whole file
  (`digest025.sh` writes /home/smarton/fasth3/data/t979/k/post/v1tm025.digest) or from sulphur's note; both must match.
- Commit c70e2d5810b4b0c6f296010a7827b1ba4a0c7a93 in worktrees/t997, on 4b3cd3a9569 (the ltx-rt tip), 45 added lines:
  `EROS_MAX_V1_TURBO_MYSTIC_025`; `SOL_DEFAULT_ON_WEIGHTS` lets the stems v1tm and v1tm025 take the t2va default with
  either fuse's weights; `SOL_DEFAULT_ON_REF` gives the 0.25 weights the 0.75 fuse's six entries (reference, text,
  image at 4 and 8 steps, to 10 s); `EROS_MAX_TURBO_STEMS` adds v1tm025. The 0.75 entries stay until sulphur says no
  box serves that file. By the user's word it lands ahead of its rows. Evidence in state/runs/3601: 308 host tests
  (test_sol_schedule_minimax_h3.py, test_policy_minimax_h3.py), `ttp checks --target origin/ltx-rt` 4 passed,
  ponytail.json pass. Not pushed at the time of writing.
- Landing: `bash tt-project/t997/land025.sh` (the hand-off's on_pass_cmd once the file is whole): digest025.sh on the
  whole file, compare with the commit's constant (a mismatch: land025.mismatch, nothing lands, ask sulphur), then
  `ttp push --detach`, marker in push025.marker. After the push: `ttp push --result "$(cat push025.marker)" --pushed`,
  `ttp note "landed: <sha> ... pushed HH:MM PST"`, a note to sulphur with the sha.
- Mystic has no low-res default (LOWRES_DEFAULTS lists only v1t), so only Sol is tied to its hash; the step cache of
  Mystic Full only if a 0.25 Full file comes (asked, no answer yet).
- Notes to sulphur: 208c28ffbb00f044 (which file name and stem will its workers load, does a 0.25 Full file come),
  1ff758acca36312b (the converted-weights folder is named by stem and byte size only, `_transformer_cache_name`, and
  the transformer's `cache.load_model` passes no `sources`: a 0.25 file served as v1tm.safetensors with the 0.75 size
  would load the 0.75 converted weights without a word; serve it as v1tm025.safetensors or delete
  comfy_pruned_v1tm_40222982784_* first). No answer by 22:25 PST. The code fix (pass `sources=[self.transformer_file]`)
  is a follow-up of its own.
- Re-run on the 0.25 file (after the landing; one 600 s job at a time, preemptable):
  1. `bash tt-project/t997/prep025.sh c70e2d5810b4b0c6f296010a7827b1ba4a0c7a93` (use the landed sha instead if the
     push rebased it): tree snapshot, and links to the converted weights sulphur's blx04 worker writes when it first
     loads the file (/home/sulphur/tt_dit_cache/*/minimax-h3/comfy_pruned_v1tm025_<bytes>_resident_adaln/...). Exit 1
     until that folder exists: we do not convert (about 10 min of weight prep does not fit a 600 s job).
  2. `ttp occupancy blx04 --step test`, then
     `T997_RESUME7=1 ttp detach chain997m --idle-ok "waits on the blx04 broker" -- bash tt-project/t997/chain997.sh m
     <sha> m10a m6a mk10a mk6 m10b m10c m6b mk10b`. Plans land-m*.plan (stem files v1tm025; mk* use fixtures-cam):
     m10a/m6a = reference, text, start frame at 4 steps; mk10a/mk6 = last and first+last frame on t2va (mk6 also the
     8-step 6 s cells); m10b/m10c/m6b = the 8-step ref2va cells; mk10b = 8-step keyframes at 10 s. Arms dense and
     default, seeds of the cases files (4243-4245; 0-2), every prompt names its camera move. Cell names stay
     `mystic-...` (drive_t979.py takes both stems); clips go to out-land-<sha12>/, apart from the 0.75 clips.
     T997_RESUME7=1: a job that runs out of its own 570 s is resubmitted and resumes (3 tries a label).
  3. Then the look, background measure and VBench as for the 0.75 rows (postk.sh for the keyframe cells, bgland979.sh
     and vbsum979.py for the ref2va cells), on the new clip folder. A cell that does not hold comes out in its own
     commit (host tests and `ttp checks` are enough for a removal). A miss on a few pairs for a large gain: 20 seeds.
- Still open beside it: video and audio reference rows (the drive has no media-reference kind) and v1t keyframe jobs
  unchecked on t2va (Turbo runs Sol by default there by its preset, as Mystic did).
- The 0.75 rows are labelled '0.75 fuse, not served' on both sheet pages (index.html edited in place; reportk.py
  carries the label for keyframes/index.html).

## Turbo (v1t) reference row (run 3601)

- Look at turbo-r2v-10s-4 seed 4245 (the one pair outside the background line: 1.57 on the arm's own mask, 1.02 on
  dense's mask; the masks are 1.4% and 4% of the frame, overlap 0.28, under a handheld camera moving 5-6 px a frame):
  png/turbo-r2v-10s-4_s4245_strip.jpg and _crop.jpg show the same framing, subject and background at frames 25, 97, 169
  and 229, with the same motion blur on the shrubs and house at 229 in both arms. No background motion the dense clip
  lacks. The look does not confirm the measure, and the cell has 3 camera pairs, not 5: turbo-r2v-10s-4 holds.
  turbo-r2v-6s-4 passed before. Both pass VBench 4 of 4.
- Change (not on the worktree branch, which must stay at c70e2d5810b for land025.sh): tt-project/t997/turbo-ref.patch,
  12 added lines on c70e2d5810b: `EROS_MAX_V1_TURBO` moves from pipeline_minimax_h3.py to policy.py (the pipeline
  imports it), `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO] = {("reference", 4): get_num_frames(10)}`, test rows. Host tests
  with it applied: 345 passed (test_sol_schedule, test_policy, test_lowres_steps; state/runs/3601/out/clip-3.log).
  Draft commit of the same tree for the device job: f73bfddb1022e4ab41b5c342eeeb2b49a2999f18 (ref refs/t997/turbo-ref,
  tree 0b2d06b83b2d318d4544dc5cefd9978b2604c51c, made with commit-tree: no hooks ran on it).
- Default-path device job: chain997t (land-t.plan `default=turbo-r2v-10s-4/1,turbo-r2v-6s-4/1`, stem v1t, tree snapshot
  tree-f73bfddb1022), blx04 broker job 290 submitted 22:31 PST 11-28. Proof (onpass025.sh runs it once chain997t.done
  exists): `python3 -I tt-project/t997/proof997.py /home/smarton/fasth3/data/t979/out-land-f73bfddb1022
  turbo-r2v-10s-4=sol turbo-r2v-6s-4=sol` -> /home/smarton/fasth3/data/t979/land-proof-f73bfddb1022.txt (the default
  clips must have 1 sparse forward and equal #979's Sol arm files).
- Landing, after the 0.25 commit is on ltx-rt and the proof passes: in the worktree on the landed head
  `git apply tt-project/t997/turbo-ref.patch`, `SKIP=check-models-do-not-import-tests git commit` (message: see
  `git log -1 f73bfddb1022`); if ltx-rt did not move, `git rev-parse HEAD^{tree}` equals 0b2d06b83b2d...; host tests
  (the three files above), `ttp checks --target origin/ltx-rt`, the lean-code lane, `ttp push --detach`, landed note,
  note to sulphur.

## Hand-off of run 3601

- retry_when `bash tt-project/t997/wait025.sh` (the 0.25 file is whole; wakes at 02:00 PST 11-29 at the latest),
  on_pass_cmd `bash tt-project/t997/onpass025.sh` (land025.sh -> land025.rc and land025.out; the Turbo proof).

## 22:32 PST update and the Turbo default-path job (run 3601, written 22:40 PST 11-28)

- Coordinator update 22:30 PST: Mystic is re-fused at 0.25, turbo and non-turbo. The 0.25 Mystic Full
  file (name not known yet; today's Full file is `v1nm`) needs its header hash in
  `MINIMAX_H3_STEP_CACHE_DEFAULTS` (policy.py, beside `EROS_MAX_V1_MYSTIC_FULL`, commit e97c7c730c4)
  in its own commit the moment sulphur sends it or the file exists; then its 6 s text row re-runs on
  that file (prompts name their own camera move).
- Disk: `templates/device-lint.sh` (run by `blx04-submit.sh`) already runs
  `harness/bin/fasth3-blx04-disk` before every submit, so the chains need no extra call. Run it by
  hand before a chain launch too. Delete latents as jobs end; keep no converted 0.25 copy of our own:
  `prep025.sh` links sulphur's converted leaf into `/home/smarton/fasth3/data/t979/dit_cache/minimax-h3/`.
  Once that link exists, `ttp note` its path so task 1007 links the same.
- 4b3cd3a9569 is in the user's chat and with sulphur (note 3742f1189c49219a): post it nowhere again.
- Turbo default path: blx04 job 290 (22:31-22:35 PST, exit 0) on draft commit f73bfddb1022 (c70e2d5810b
  plus `turbo-ref.patch`). `/home/smarton/fasth3/data/t979/land-proof-f73bfddb1022.txt`: proof997 pass;
  turbo-r2v-10s-4 and turbo-r2v-6s-4 default clips have 1 sparse forward and equal #979's Sol-arm
  files by md5 (video and audio); timed clips 9.3 s (10 s) and 6.14 s (6 s). The Turbo commit is ready
  to land after c70e2d5810b: apply the patch on the landed head, host tests, `ttp checks`, the
  lean-code lane, `ttp push --detach`.

## Run 3608 (22:45 PST 11-28): the 0.25 landing runs from a detached watcher

The daemon refused `onpass025.sh` as `on_pass_cmd` (an on-pass command must end the task with a hand-off
in `$TTP_RESULT`; this task goes on after the push). So the landing runs model-free from a detached
job instead: `land025w` (run 3608) = `t997/watch025.sh`: it waits on `wait025.sh`, then runs
`onpass025.sh` (land025.sh). The hand-off waits on `land025w`'s rc file, with no `on_pass_cmd`.
Read `t997/land025.rc` and `land025.out` first on the next wake.

## Run 3610 (22:52 PST 11-28 to about 23:40 PST): three landings, the 0.25 re-runs wait model-free

Landed on ltx-rt (each its own commit; `ttp push --detach` from the worktree):
- c70e2d5810b, 22:55 PST: the Turbo 0.25 hash (`EROS_MAX_V1_TURBO_MYSTIC_025`, f0e1d2f0...) takes the
  0.75 fuse's Sol defaults. `land025w` had done it; landed note and sulphur reply 6a909acd803004eb sent.
- beb01a56b88, 23:12 PST: the Full 0.25 hash (`EROS_MAX_V1_MYSTIC_FULL_025`, efef1467...) takes the
  0.75 fuse's step-cache default (6 s text jobs only; off switch `MINIMAX_H3_STEP_CACHE=0`).
- bc83f80b9d3, 23:12 PST (same push): Turbo (v1t) reference jobs at 4 steps run Sol by default up to
  10 s on ref2va (off switch `H3_SOL_ATTN=0`; proof: blx04 job 290, section above).
- Evidence: push marker `state/pushes/t997-20261129-070929-3562086.json`; `runs/3610/checks997d.log`
  (`ttp checks --target origin/ltx-rt`: 4 passed on bc83f80b9d3c); `runs/3610/ponytail.json` (pass on
  that head); 345 host tests with `runs/3610/h3t.sh <test ids>` (a host-only pytest wrapper; the new
  Full test fails on the base with AttributeError `EROS_MAX_V1_MYSTIC_FULL_025`).
- Sulphur has all three: reply 123ef4bd3b9a7ff7 (23:24 PST) for beb01a56b88 and bc83f80b9d3. Post
  none of them again. The 0.75 entries stay until sulphur says no box serves them.

Coordinator update 23:11 PST: do not wait for sulphur's converted weights. Task 1007 converts v1tm025
once into `/home/smarton/fasth3/data/shared/v1tm025/` (lock `shared/v1tm025.lock`, marker
`CONVERTED.ok` written last); use that or sulphur's leaf, whichever exists first, by links only (one
converted copy, about 39 G a leaf). Same rule for v1nm025 (`shared/v1nm025/`; say so in a note first
if a copy would take the data folder over 780 G; it was at 672 G at 22:47 PST).

Tools made for it (all model-free):
- `t997/leaf025.sh <stem>`: prints the one converted leaf (rc 0), rc 1 not yet, rc 4 a model run must
  look (marker without a leaf, or the file whole for 30 min with no leaf and nobody on the lock).
- `t997/prep025.sh <commit> <stem>`: now takes its leaf from `leaf025.sh` and links it under
  `/home/smarton/fasth3/data/t979/dit_cache/minimax-h3/`.
- `t940/setup940.sh`, `run940.sh`, `run940cam.sh`, `chain940cam.sh`: `T940_STEM` (file stem, default
  v1nm), `T940_LEAF` (links to a given leaf instead of a reflink copy), `T940_TASK`,
  `T940_SCORE_LOCAL`. The 0.25 row writes to `/home/smarton/fasth3/data/t940/out/f158cam-v1nm025/`,
  state `t940/chain940cam-v1nm025.{state,log,results,done}`.
- `t997/rerun025.sh m|f <commit>`: the watcher. Waits for `leaf025.sh`, checks the file's header hash
  is in policy.py at the commit (else note and rc 7), sets up, takes
  `/home/smarton/fasth3/data/t979/rerun025.lock` (one chain of ours at a time), waits for a free box
  and the disk check, then runs `chain997.sh m <commit> m10a m6a mk10a mk6 m10b m10c m6b mk10b`
  (clips in `/home/smarton/fasth3/data/t979/out-land-bc83f80b9d3c/`, end marker `t997/chain997m.done`)
  or `t940/chain940cam.sh` for the Full row. rc: the chain's; 3 set-up failed; 4 from leaf025.sh;
  5 nothing after 10 h; 6 box or disk held 4 h; 7 hash not in policy.py.

Running now (started 23:23 PST, run 3610, on bc83f80b9d3c2f97e31d75ba6a8de2719c3df242):
- `rerun025m2` -> `state/runs/3610/rerun025m2.rc` and `.log` (v1tm025: the 8 Sol rows)
- `rerun025f2` -> `state/runs/3610/rerun025f2.rc` and `.log` (v1nm025: Full 6 s text step-cache row)
- The hand-off waits on `bash tt-project/t997/wait-rerun025.sh <m rc file> <f rc file>`: 0 once either
  watcher has ended, so the other may still run at the wake: wait on it again after judging the first.
- (`rerun025m.rc` and `rerun025f.rc`, both 137, are the first launch, stopped by me to add the
  `ttp progress report result` lines; ignore them.)

State of the files at 23:23 PST: `/home/sulphur/models/v1/.v1tm025.safetensors.part` has stood at
36,932,157,440 bytes (of 40.22 GB) since 22:57 PST and no process on blx04 has it open: the copy looks
stalled (sulphur asked in 123ef4bd3b9a7ff7; never touch om-f3-gbh01). No v1nm025 on blx04. No
`/home/smarton/fasth3/data/shared/` yet.

Finding (noted for the coordinator and #1007): a conversion has no CPU route (the weight prep in
`models/tt_dit/utils/cache.py` runs on the device) and does not fit a 600 s job: sulphur's leaves took
501 s (v1tm), 527 s (v1nm), 438 s (v1t) from first to last file, beside the model load, and the leaf
is published by one rename at the end, so a cut job leaves nothing. The watchers do not convert; on
rc 4 decide: a 900 s job (the spec allows it only when 600 cannot fit; never 1200), or a prep that
keeps its staging folder between jobs. Take `shared/<stem>.lock`, run `fasth3-blx04-disk` first and
record `ttp machines change add blx04 "FastH3 converted weights of <stem> under
/home/smarton/fasth3/data/shared/<stem>" --undo "rm -rf ..." --expires 2026-12-05`.

Next wake (a watcher's rc file exists):
- m chain, rc 0: judge the 8 rows as the 0.75 rows were judged: the look, `bgland979.sh` and
  `vbsum979.py` for the ref2va cells, `postk.sh` for the keyframe cells, on the new clip folder;
  scoring only through `harness/bin/fasth3-score`. A row that swims or misses: its entry comes out in
  its own commit (host tests and `ttp checks` are enough to land it), `ttp note` at once and tell
  sulphur. A miss on a few pairs for a large gain: 20 seeds before the verdict.
- f chain, rc 0: read `out/f158cam-v1nm025/summary.txt`; the camera-motion VBench imaging rule
  decides (the 0.75 row passed at -0.002); check the default arm reused steps.
- rc 7: ask sulphur which file the hash belongs to. rc 5 or 6: relaunch the watcher after checking
  the copy and the box. rc 3: read the watcher's log.
- When both rows are judged: `ttp obligation receipt o225 "<evidence>"`.

## Run 3617 (00:35 to about 01:20 PST 11-29): both 0.25 files are on blx04, the v1nm025 conversion is this task's

Coordinator updates 00:10 and 00:31 PST 11-29: sulphur staged both files under
`/home/sulphur/models/v1/staging-m025/` (where the watchers did not look) and hard-linked them into
`/home/sulphur/models/v1/` at 00:42 PST. The v1tm025 conversion is task 1007's (done: blx04 job 316,
253.8 s, `shared/v1tm025/CONVERTED.ok`); the v1nm025 conversion is this task's.

- `where025.sh <stem>`: the one place that says where a Mystic file is (v1/ first, else staging-m025/;
  exit 1 while a `.part` is in either folder). Called at each poll and each job start by `leaf025.sh`,
  `rerun025.sh`, `prep025.sh`, `run997.sh`, `t940/run940.sh`, `t940/setup940.sh`. Read only.
- Both files checked through `fasth3-cpu` (run 3617 `sha025.log`): v1nm025 40222982264 bytes, sha256
  7215ea70...811fc; v1tm025 40222982784 bytes, sha256 947beb86...a421: as expected. Fixture
  `/home/smarton/fasth3/data/t979/k/post/v1nm025.sha256` (sum, device:inode:mtime).
- Conversion of v1nm025: `chainconv025.sh <commit>` (detached driver, lock
  `/home/smarton/fasth3/data/t979/conv025-v1nm025.lock` held while it lives) submits `conv025.sh` as ONE
  900 s preemptable blx04 job (`spec-conv025.txt`; `blx04-submit.sh` caps every other job at 600 s; never
  1200, message id 945). The job builds the pipeline without warm-up (`drive_conv025.py`), writes the
  leaf into `/home/smarton/fasth3/data/shared/v1nm025/<N>/<L>` under flock on `shared/v1nm025.lock` and
  writes `CONVERTED.ok` last. `<TT_DIT_CACHE_DIR of t940>/minimax-h3/<N>` is a link to `shared/v1nm025/<N>`:
  one copy. Ledger: blx04 change #6654 (undo `rm -rf /home/smarton/fasth3/data/shared/v1nm025`, ends
  2026-12-05). Results: `chainconv025.results`, state `chainconv025.state`, log `chainconv025.log`,
  end marker `chainconv025.done`.
- First launch (00:59 PST) ended at set-up, rc 3: `t940/setup940.sh` could not link over links whose
  target is gone. Sulphur dropped the VAE leaves `TP1_0_mesh4x8_fp32` and `..._c42e2d98bd5de` from
  `/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/` at 20:17 PST 11-28 (it now holds
  `..._cf1d9ca7acaf4` and `..._c35148666241e`). `setup940.sh` now takes such links out first; the
  decoder link goes to FastH3's own leaf in `data/t772/dit_cache/all` (written 21:14 PST 11-28).
  The Turbo chain's folder (`data/t979/dit_cache`, through `data/t828`) has its own real decoder leaf.
- Watchers: m = run 3610 `rerun025m2.rc`, NOT restarted: it found the file at 00:42 PST and its chain
  (`chain997.sh m`, started 00:48 PST) was inside a submit; its jobs read the patched `run997.sh` at
  each start. f = run 3617 `rerun025f3.rc` (the old `rerun025f2` was stopped, rc 137). Conversion
  driver = run 3617 `chainconv025b.rc` (`chainconv025.rc` is the failed first launch).
- Admission: the m chain, the conversion driver and later the f chain all submit as task t997, one job
  at a time, and wait while two FastH3 jobs are queued on blx04 (at 01:05 PST: t1013's 318 and
  t1007's 319 behind sulphur's 317).
- Room: `/home/smarton/fasth3/data` 673 G at 00:41 PST, 712 G at 00:56 PST (task 1007's v1tm025 leaf,
  39 G); about 751 G expected with the v1nm025 leaf: under 780 G, so no hard-link pass and no delete
  was needed. The driver writes the size after the conversion into `chainconv025.results`.

Next wake (`wait-rerun025.sh` over the three rc files):
- `chainconv025b.rc` 0: the leaf is there; the f watcher goes on by itself (it waits for the m chain's
  `rerun025.lock`, then runs `t940/chain940cam.sh` for v1nm025). Wait again on the two watchers.
  Not 0: read `chainconv025.results` and the job's broker log; the f watcher then ends rc 4.
- m or f watcher ended: as in the "Next wake" list of run 3610 above. Turbo rows and the Full row are
  judged and reported apart, neither waits for the other.
- Once the Full row and its scoring are in and sulphur's own v1nm025 leaf exists: remove
  `shared/v1nm025`, relink, close ledger #6654.

## Run 3622 (01:35 to about 01:50 PST 11-29): the Full watcher's false "hash not in policy.py", fixed and restarted

- `rerun025f3` ended rc 7 at 01:21 PST although `efef1467...03cc` is on line 234 of policy.py at
  bc83f80b9d3. Cause: `rerun025.sh` line 31 was `git show <commit>:policy.py | grep -q "<hash>"` under
  `set -o pipefail`. git writes the 29,868-byte file in two writes (16,384 + 13,484); the hash is at byte
  12,287, so grep ends on its match after the first and git's second write dies of SIGPIPE (rc 141): the
  pipeline fails and reads as "absent". Reproduced in a plain script: 6 of 200 tries (not in the tool
  shell, where `grep` is a function). The commit was in the checkout (no `fatal:` line in the log).
- Fix (root commits 39d89a20fe7, 83576f816d2): the file is read into a variable first (a failed read is
  rc 3, not 7), then `grep -qF <<<`; a header hash that is not 64 characters is rc 3. New check: 0 of
  200 false, absent hash rc 7, unknown commit rc 3. No other t997 or t940 script pipes into `grep -q`;
  the `| head -1` lines there read one-write outputs.
- Lock: `rerun025.sh` now takes `data/t979/rerun025<m|f>.lock` (one chain a file), so the Full chain does
  not wait for the Turbo chain's 8 units; the broker admission (`fasth3-blx04-locked-run`: at most two
  FastH3 jobs waiting) orders the jobs. The live m watcher (run 3610 `rerun025m2`) runs the old file
  (replaced by rename) and holds the old `rerun025.lock`: untouched.
- Watchers now: m = run 3610 `rerun025m2.rc` (unit m10a = blx04 job 326, queued 01:32 PST);
  f = run 3622 `rerun025f4.rc` (started 01:39 PST; hash check passed, `setup940.sh` done; unit
  `f158cam-v1nm025.1` pending: refused while 325 of t1007 and 326 wait; 160 tries, about 3 h).
  Probe: `t997/wait-rerun025.sh <m rc> <f4 rc>` (0 once either ended).

Next wake (either watcher ended; judge that set and wait again on the other, neither waits for the other):
- f rc 0: read `/home/smarton/fasth3/data/t940/out/f158cam-v1nm025/summary.txt` and the sheet
  `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f158cam-v1nm025/`; verdict as in run 3610's
  list (VBench not worse than full steps, the look, audio's own quality, background rows). Holds: report,
  o225 progress. Misses: its own commit taking EROS_MAX_V1_MYSTIC_FULL_025's step-cache entry out, host
  test by id, `ttp checks --target origin/ltx-rt`, `ttp push --detach`, note to sulphur at once.
- m rc 0: the 8 v1tm025 rows, each cell by its own verdict (run 3610's list).
- Any other rc is handled in the wake that sees it: 3 set-up (read the watcher log), 4 conversion leaf,
  5/6 box or disk held for hours, 7 hash truly absent at that commit, 9 or a chain marker rc: read
  `t940/chain940cam-v1nm025.results` / `t997/chain997m.results` and the job's broker log (last 20 lines,
  first error line), fix, restart under a new name. A row is never left unstarted.
- After the Full row and its scoring: remove `shared/v1nm025` once sulphur's own leaf exists, relink,
  close ledger #6654.

## Run 3646 (05:56 to about 06:30 PST 11-29): the Full 0.25 row holds; the Turbo 0.25 rows are scored as they render

Full 0.25 row (watcher `rerun025f4` rc 0; blx04 job 337, code bc83f80b9d3c, v1nm025, 6 s text jobs, two
camera-motion prompts, 5 seeds, arms off = `MINIMAX_H3_STEP_CACHE=0` and default = unset): **PASS**, no code
change, `EROS_MAX_V1_MYSTIC_FULL_025`'s step-cache entry (beb01a56b88) stays.
- Default applies: reused 22, 23, 23, 22, 22 of 49 steps.
- Background (bgstab, off -> default): 3.120 -> 2.869, 0.124 -> 0.080, 1.149 -> 1.343, 1.371 -> 1.218,
  0.434 -> 0.436; mean 1.240 -> 1.189 px a frame (x0.96, difference -0.05). All five count.
- VBench default / off: subject 0.8987 / 0.8994, background 0.9236 / 0.9199, motion smoothness 0.9829 /
  0.9815, imaging 0.6960 / 0.6990 (per seed -0.012, +0.012, -0.005, -0.013, +0.005; off's spread 0.661-0.748).
- Look: 5 det sheets, one over sheet, one swim picture as stills: equally sharp, nothing doubled or smeared.
- Audio: 0.7-0.9 LU quieter than off (-41.4 to -45.1 LUFS), peaks -18.8 to -33.5 dB, no clipping. The speech
  check did not run: `t940/audio940.py` has no cases for the camera prompts (KeyError 'cam1', as on the 0.75 row).
- First pass: PSNR 24.63-31.66 dB. Clip time, a by-product on a loaded host: about 27.7 s against 48.5 s.
- Written up: `/home/smarton/fasth3/private/t940-stepcache-mystic-full/f158cam-v1nm025/VERDICT.txt`.
- `shared/v1nm025` and ledger #6654 stay: sulphur's cache
  (`/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/`) has no `comfy_pruned_v1nm025_*` leaf at 06:14 PST.

Turbo 0.25 rows (chain997m, watcher run 3610 `rerun025m2`, still rendering): m10a (job 326), m6a (332),
mk10a (338), mk6 (350), m10b (356, ended 06:08 PST) are done, each exit 0; m10c, m6b, mk10b are left (about
1 h each with the broker's admission wait: chain end about 09:00-09:30 PST). Result rows: dense
`H3_SOL_ATTN=0` 0 sparse forwards; default (no switch) 1 sparse forward at 4 steps (ddds) and 5 at 8 steps:
the default applies on the 0.25 file. Clips: `/home/smarton/fasth3/data/t979/out-land-bc83f80b9d3c/<cell>/`.

New post tools for these rows (the 0.75 scripts `postk.sh`, `bgland979.sh` are fixed to the 0.75 folders):
- `t997/cells025.py`: points t979's tools (frames979, audio979, vblist979, vbsum979) at the 20 cells; files
  under `/home/smarton/fasth3/data/t979/m025/` (bg/, vb/, post/, psnr979.json), sheet
  `/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/index.html`. `whole` lists the cells whose clips are
  all there; `left [first]` counts the score lines left.
- `t997/reportk.py` takes the cells module from `T997_CELLS` (cellsk by default, cells025 here) and its
  KINDS (job kind at a step count, both lengths together), LOOK file (`look025.json`), TITLE and INTRO.
- `t997/post025.sh`: one detached model-free job, started 06:10 PST as run 3646 `post025b` (the first launch
  `post025` was stopped after 2 min with `ttp detach --stop` to add result reports). Three scoring streams in
  blx04's 4 places (`fasth3-score --py vbbatch979.py`, no exabox: the spec keeps this task off it): the three
  fast dimensions of every clip first, then motion_smoothness of each cell's first seed (4243 or 0), then of
  its second (4244 or 1). Every 2 min: bgstab of each cell that became whole, frames, audio (best effort),
  `post/vbsum.txt`, `post/report.txt` and the page. Each cell's background rows and each scoring turn is a
  `ttp progress report result` (key t997-post025). Markers in `m025/post/`: `stage1.done` once the 12 cells of
  the first four units (the ten 4-step cells and the two 6 s keyframe cells at 8 steps) have fast rows on
  every seed and first-seed motion rows; `all.done` at its end. Exit 0 nothing left, 1 lines left or a look
  step failed, 3 gave up (14 h, or a stream scored nothing 40 turns in a row). Safe to rerun.
- Scoring load: 200 score lines (120 fast at about 2-3.5 min, 80 motion at about 10-17 min); the 4 places are
  shared with t1007, t1013 and t1020. Stage 1 expected about 10:00-11:00 PST, everything about 15:00-18:00 PST.
  The clips of m10c, m6b and mk10b render while the host scores: their clip times are by-products only.
- Probe: `t997/wait-post025.sh <runs/3610/rerun025m2.rc> <runs/3646/post025b.rc>
  /home/smarton/fasth3/data/t979/m025/post/stage1.done` (0 when the m watcher ended with another exit than 0,
  when the marker is there, or when post025b ended).

Next wake:
- The m watcher ended non-zero (the probe's first line says so): read `t997/chain997m.results`, the watcher
  log and the failed job's broker log (last 20 lines, first error line), fix, restart under a new name; the
  post job needs no restart (it waits for `chain997m.done`; if the chain is restarted under another marker,
  relaunch post025.sh with `T997_POST_CHAIN=<marker>` once post025b has ended).
- `stage1.done` there: judge the 12 first cells, each by its own verdict, from `m025/post/report.txt`
  (background kinds, first pass, clips), `m025/post/vbsum.txt` and the sheet (strips, crops, bg pictures);
  write the look into `t997/look025.json` ({"result": text, "cells": {id: text}}) and rerun
  `T997_CELLS=cells025 python -I t997/reportk.py`. Report these cells (chat message, `ttp note`, o225
  progress). A cell that swims or misses: its entry out of `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]`
  (ref2va cells) in its own commit on a `-land` branch off origin/ltx-rt, host tests by id,
  `ttp checks --target origin/ltx-rt`, `ttp push --detach`, `landed:` note, note to sulphur. The keyframe
  cells ride on `SOL_DEFAULT_ON_WEIGHTS["v1tm025"]` (the whole t2va default): a keyframe kind that fails
  needs its own narrowing there. A miss on a few pairs for a large gain: 20 seeds before the verdict.
  Then wait again with the probe's third argument `first-seeds` in place of the marker: it passes once all 20
  cells have fast rows and first-seed motion rows (expected about 11:00-11:30 PST), so the 8-step cells of the
  last four units are judged before every second-seed motion row is in (post025b's end, about 14:00-16:00 PST).
- `first-seeds` passed: judge the 8 cells of m10b, m10c, m6b, mk10b the same way on their fast rows,
  first-seed motion rows, background rows and the look; `ttp obligation receipt o225` once all 20 are judged.
  The second-seed motion rows are a confirmation: wait on post025b's end (probe without a third argument) and
  read `m025/post/vbsum.txt` once more; a cell they turn goes back to the verdict rule.
- post025b ended: rc 0 = every row is in (judge whatever is not judged yet). rc 1 or 3: read its log's tail,
  rerun it under a new name.
- `shared/v1nm025` / ledger #6654: remove and close only once sulphur's own v1nm025 leaf exists.

## Run 3659 (11-29, about 09:15-10:15 PST): the window, the look of 18 cells, the 20-seed extension

What happened
- The render watcher (rerun025m2) ended rc 1 at 09:15 PST: unit mk10b's three queued jobs (385, 392, 397)
  were cancelled in the queue by sulphur for the window the user ordered in sulphur's chat (sulphur's message
  id 6225; live job `window6225`, `hold_window.sh`; sulphur expects to end it about 10:30 PST, 11:30 PST at
  the latest). No job of ours failed. The chain counted each cancelled job as a try.
- mk10b restarted as its own watcher: `rerunmk10b.sh` (detached in run 3659, rc file
  `state/runs/3659/rerunmk10b.rc`, chain name `mb`: `chain997mb.*`). It holds the re-run's lock
  (`/home/smarton/fasth3/data/t979/rerun025m.lock`), waits up to 4 h (to about 13:25 PST, then exit 6) while
  a window (`hold_window.sh` in a process's command line), a live stream (`ttp occupancy blx04 --step test`)
  or the disk check holds the box, then runs the one unit and writes the chain's rc to `chain997m.done`
  (post025b's marker; the first chain's marker is kept as `chain997m.done.r1`).
- `blx04-submit.sh` has its own window gate (exit 75) ahead of device-lint, which refuses the same way since
  09:36 PST. A 75 with that text is a wait: `chain_job` retries a refused submit for 2 h.
- post025b (run 3646) kept scoring through all of this.

The look (18 of 20 cells, 54 pairs): `look025.json`
- No tile seams, grid edges, ghosting or framing drift in any pair. Fast VBench rows within dense's spread
  on all 18 cells; background rows level (0 pairs outside in every kind).
- The ten 4-step cells and the two 6 s keyframe cells at 8 steps: no visible worsening.
- mystic-r2v-10s-8, mystic-r2v-6s-8, mystic-t2v-6s-8: detail differs at equal quality.
- First results (a miss on 1 pair of 3 for a large gain: 20 seeds before a final verdict; the default stays
  on meanwhile, off switch `H3_SOL_ATTN=0`):
  - mystic-i2v-10s-8 (-2.54 s a clip): seed 4243, the drink can's print is clearly softer, frames 150-237.
  - mystic-i2v-6s-8 (-1.13 s): the same can, marginally softer.
  - mystic-t2v-10s-8 (-2.58 s): seed 4245, a second walking stick from frame 205.
- Tools for the look: `soft025.py` (fine detail of the default over dense per pair: `m025/post/soft.txt`;
  image cells at 8 steps 0.963-0.999 on the frame, lowest late window 0.857; text cells 1.009-1.025: a first
  pass, never a verdict) and `closer025.py` (one window of both arms at several frames:
  `<sheet>/m025/closer/`).

The 20-seed extension of the three first-result cells
- Seeds: the re-run's 4243-4245 (cases ex2, ex3, ex6) plus 4246-4262 on sulphur's bench cases in the order
  ex1, ex4, ex5, ex2, ex3, ex6 (`prep20.sh` writes `/home/smarton/fasth3/data/t979/fixtures20/cases.json`
  from ltx-server's `tools/ltx_cases`, read only). 20 pairs a cell: ex2 and ex3 four each, the others three.
- Renders: root `/home/smarton/fasth3/data/t979/x20` (its `dit_cache` links the re-run's), clips
  `x20/out-land-bc83f80b9d3c/<cell>/<arm>_s<seed>.mp4`. Units (one 600 s preemptable job each, `land-x*.plan`,
  `.stem` v1tm025, `.cases` fixtures20): x10ia (image 10 s, first 9 seeds), x10ib (the other 8), x6i (image
  6 s, 17), x10ta (text 10 s, 9), x10tb (8). A 10 s cell at 8 steps does not fit 17 seeds x 2 arms in one job.
- Watcher `runx20.sh <commit>`: detached in run 3659 as `runx20` (rc `state/runs/3659/runx20.rc`, log beside
  it). It waits for the re-run's lock (so mk10b goes first), then up to 6 h for no window, no live stream and
  the disk check (exit 6 if none), then runs `chain997.sh x20 <commit> x10ia x10ib x6i x10ta x10tb` with
  `T997_RESUME7=1`, `T997_FILE` (where025.sh) and `T997_OUT=<x20 root>`. Chain files `chain997x20.*`.
- Post: `postx20.sh <rc file of runx20>` (detached as `postx20`; `cells20.py` points t979's tools at the
  x20 root, files under `x20/m025/`, page and pictures `<sheet>/m025/x20/`). It links the re-run's three
  seeds in (clips, audio, fast score logs), scores the fast VBench rows of the 102 new clips (3 streams),
  and per whole cell writes background rows, `post/vbsum.txt`, `post/report.txt`; after the chain's end also
  `post/soft.txt` and the blind pictures (`blind20.py`: `<sheet>/m025/x20/blind/<cell>_s<seed>_frames.jpg`
  and `_detail.jpg`, arms as A and B in an order drawn per pair; key `x20/m025/post/blind-key.json`).
  Tested on a scratch root with the re-run's 9 pairs (`T997_X20_NEW=0`); that test's background rows were
  reported under the key t997-postx20 with "(3 pairs)": they are the test, not extension clips.

The extension's verdict rule (written before any extension clip exists)
- The look is blind: a reader who has not seen the key marks, per pair, which of A and B is visibly worse at
  viewing size (soft texture or print, a doubled, missing or smeared object, artifacts), or neither. Then the
  key is applied: d = pairs where the default is worse, e = pairs where dense is worse.
- A cell fails (its entry comes out of `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]`) if d - e >= 4, or
  any pair shows tile seams or grid artifacts in the default, or imaging quality (VBench, 20 pairs) is lower
  than dense beyond its spread, or the background rule fails (mean ratio over the line on 5 or more counted
  pairs with a mean difference over 0.1 px a frame).
- A cell passes if d - e <= 1 and none of the above.
- d - e of 2 or 3: by kind. Flaws a viewer sees without a side-by-side (a smeared label, a doubled object)
  fail the cell; detail that only differs passes, with the note.
- The fine-detail ratio (`soft.txt`) and PSNR are a first pass beside it, never a verdict.

Stage 1 judged (10:01 PST): 12 of 20 cells pass on v1tm025
- The ten 4-step cells (mystic-r2v/t2v/i2v at 6 s and 10 s, t2va-mystic-last and -firstlast at 6 s and 10 s) and
  the two 6 s keyframe cells at 8 steps (t2va-mystic-last-6s-8, t2va-mystic-firstlast-6s-8).
- Evidence (`m025/post/vbsum.txt`, `report.txt`, `look025.json`): subject, background and imaging within dense's
  seed spread on 3 seeds in every cell; first-seed motion gaps (default - dense) -0.0003, -0.0003, -0.0002,
  +0.0004, -0.0004, -0.0001 (ref2va 4-step cells), -0.0011, -0.0007, +0.0012, -0.0000 (keyframe 4-step cells),
  +0.0028, +0.0056 (6 s keyframe cells at 8 steps); background measure 0 pairs outside the line in every kind;
  the look: no visible worsening, no seams. The 24 second-seed motion rows are a confirmation still to come.
- Reported: `ttp note`, o225 and o93 progress, note bdfe52247e734e33 to sulphur (status, the three first
  results, the off switch). Mark `m025/post/judged.stage1` written.
- postx20's test ended rc 0 (links, background rows, soft.txt, blind pictures and key, vbsum, report); the
  scratch roots are removed. The real `postx20` runs since 10:01:49 PST (rc `state/runs/3659/postx20.rc`,
  14 h limit), "lines left 102 0 0" at its start.

Next wake (`wait997.sh` is the probe: it wakes on the first of the events below that no wake has handled;
a wake that handled one writes `/home/smarton/fasth3/data/t979/m025/post/judged.<name>`, names mk10b, runx20,
stage1, ref8, first, postx20, post025; a restarted watcher's new rc file goes in `wait997.watchers` and its mark
is removed)
- `rerunmk10b.rc` there. 0: the two 10 s keyframe cells at 8 steps are rendered; post025b scores them (if
  post025b ended before, rerun `post025.sh` under a new name). Not 0: 6 = the box was held 4 h, 1 = tries
  used up (read `chain997mb.results` and the jobs' broker logs: cancelled in the queue is not a failure);
  relaunch `rerunmk10b.sh` under a new name. runx20 waits on the same lock and starts by itself.
- ref8 (the six ref2va 8-step cells have their first-seed motion rows): judge mystic-r2v-10s-8, mystic-r2v-6s-8
  and mystic-t2v-6s-8 (the look is in look025.json), report them, write `judged.ref8`. first (all 20): the two
  mk10b cells, after their look.
- `m025/post/stage1.done` there: judge the 12 stage-1 cells (look025.json has the look; `post/vbsum.txt`
  for the first-seed motion rows) and report them. Then the 8 others at `first-seeds` (after mk10b's clips:
  rerun `soft025.py`, look at the two cells, add them to look025.json).
- `runx20.rc` there. 0: wait for postx20 (`x20/m025/post/all.done`). 6 or 1: as for mk10b, relaunch under
  a new name and relaunch postx20 with the new rc file once the old one ended.
- postx20 ended: the blind look (subagents read `blind/*.jpg` without the key; then apply the key), the
  per-pair table (report.txt background rows, soft.txt, vbsum.txt), the verdict by the rule above, per cell.
  A fail: the entry out in its own commit on a `-land` branch off origin/ltx-rt, host tests by id,
  `ttp checks --target origin/ltx-rt`, lean-code lane, `ttp push --detach`, `landed:` note, note to sulphur.
  `ttp obligation receipt o225` once all 20 cells are judged.

## Run 3668 (11-29, about 10:40-10:55 PST): three more 0.25 cells pass, the window outlasts the first wait

Event ref8 judged (10:48 PST): 15 of 20 cells pass on v1tm025
- mystic-r2v-10s-8, mystic-r2v-6s-8 and mystic-t2v-6s-8 pass (default against dense, 3 seeds, `m025/post/vbsum.txt`,
  `report.txt`, `soft.txt`, `audio.log`, `look025.json`):

  | cell | subject | background | imaging | motion, first seed | background pairs outside | fine detail | clip |
  |---|---|---|---|---|---|---|---|
  | mystic-r2v-10s-8 | +0.0012 | -0.0019 | -0.0015 | -0.0006 | 0 (ratios 0.95, 1.03, 1.18; line 2.52) | 1.003 | 17.22 -> 14.61 s |
  | mystic-r2v-6s-8 | +0.0027 | +0.0008 | +0.0001 | +0.0014 | 0 (1.04, 1.16, 1.04; line 2.27) | 0.992 | 10.70 -> 9.63 s |
  | mystic-t2v-6s-8 | +0.0012 | -0.0035 | -0.0003 | -0.0006 | 0 (0.90, 1.18, 0.91; line 2.33) | 1.022 | 10.13 -> 9.30 s |

  All three fast dimensions within dense's seed spread. First pass: PSNR 23.78, 23.44, 23.83 dB, PCC 0.956, 0.950,
  0.958. Audio: served level within 0.2 LU of dense, clipped 0.0000% in both arms. Look: detail differs at equal
  quality; reference 10 s seed 4245 has two small background patches that move a little more with the default
  (+0.073 px a frame, ratio 1.18 against the line 2.52), no artifact in the stills.
- No code change: the entries are already on ltx-rt (bc83f80b9d3). Mark `m025/post/judged.ref8` written.
  Reported: `ttp note`, o225 and o93 progress, note f64f6fb067bf42a3 to sulphur.
- Open: mystic-t2v-10s-8, mystic-i2v-10s-8, mystic-i2v-6s-8 (first results, 20-seed extension: unit runx20, then
  postx20) and t2va-mystic-last-10s-8, t2va-mystic-firstlast-10s-8 (unit mk10b: no clips yet).

The window (coordinator updates 09:38, 10:10, 10:24 PST)
- sulphur's user-ordered blx04 window went on as window6225b and window6225c (`hold_window2.sh`) with its hold file
  `blx04.test-hold`, until 13:55 PST at the latest. The running rerunmk10b's wait matched `hold_window.sh` only, so
  it started chain997mb at 10:44 PST; every submit is refused by the shared check
  (`harness/bin/fasth3-blx04-users-first`, exit 75) and logged "submit refused (try N)": a wait, not a try of the
  unit. `CHAIN_SUBMIT_TRIES=400` x 45 s (project commit e6ec324e321) carries it to about 16:00 PST. Not restarted.
- `rerunmk10b.sh` and `runx20.sh`: `window()` is now the shared check's exit 75, for any relaunch. The running
  watchers keep the old wait (started before the change) and rely on the 400 refused-submit retries, runx20's
  chain too.
- If rerunmk10b ends 1 (tries used up while the window still held) or 6: relaunch under a new name, put the new
  rc file in `wait997.watchers`; it is no failed unit.

Next wake: unchanged list above, without ref8 (handled). Expected: the hold lifts by 13:55 PST, mk10b's job
(600 s) then post025b's rows -> event `first` (look at the two keyframe cells with `soft025.py` and
`closer025.py`, add them to `look025.json`, judge); runx20's five jobs after mk10b, then postx20.
- `tick997.sh 12:40 14:40` (detached in run 3668 as `tick997`, rc `state/runs/3668/tick997.rc`): at those times
  it records the probe's line and the newest chain log's last line as progress on o225 and o93, model-free. It
  is no watcher of the probe; a later wake need not wait for it.

## Run 3679 (11-29, about 13:30-13:55 PST): the two 10 s keyframe cells at 8 steps pass, 17 of 20 judged

Event first judged (13:40 PST): mk10b's job 427 (submitted 12:33 PST, completed exit 0 at 12:59 PST)
- t2va-mystic-last-10s-8 and t2va-mystic-firstlast-10s-8 pass (default against dense, seeds 0-2,
  `m025/post/vbsum.txt`, `report.txt`, `soft.txt`, `audio.log`, `look025.json`):

  | cell | subject | background | imaging | motion, first seed | background pairs outside | fine detail | clip |
  |---|---|---|---|---|---|---|---|
  | t2va-mystic-last-10s-8 | +0.0005 | +0.0035 | -0.0009 | -0.0010 | 0 (ratios 1.13, 1.06, 1.17; line 3.54) | 1.009 | 16.42 -> 13.88 s |
  | t2va-mystic-firstlast-10s-8 | -0.0007 | -0.0029 | +0.0001 | +0.0008 | 0 (1.09, 1.00, 1.06; line 4.03) | 1.001 | 18.80 -> 15.54 s |

  All three fast dimensions within dense's seed spread. Default flags `dddsssss` (5 sparse forwards). First pass:
  PSNR 25.23 and 27.59 dB, PCC 0.978 and 0.987. Audio: served level within 0.1 LU of dense, clipped 0.0000% in
  both arms. Look (6 strips, 2 crops): last frame, detail differs at equal quality (shop-sign lettering, the
  fruit on the stall early in seed 1), the end picture matches; first+last, no visible difference.
- No code change: the entries are already on ltx-rt (bc83f80b9d3). Mark `m025/post/judged.first` written.
  Reported: `ttp note`, o225 and o93 progress, note cf11e2913f7e6870 to sulphur.
- Open: mystic-t2v-10s-8, mystic-i2v-10s-8, mystic-i2v-6s-8 (20-seed extension). runx20's chain (chain997x20)
  has no job in yet: x10ia.1's submit is refused by the users-first check (try 33 at 13:40 PST: "two FastH3 jobs
  already wait on blx04 ... this chain: t997, rank 1 ... next of those waiting"): a wait, 400 tries x 45 s.
  postx20 waits on it (102 score lines left). post025b has 2 second-seed motion rows left (event post025).

tick997
- The 12:40 PST tick recorded nothing: `ttp obligation progress --task 997 ...` is refused ("unrecognized
  arguments"); `--task` goes before `progress`. Fixed in `tick997.sh`; the old job was stopped
  (`ttp detach --stop`), the fixed one runs as `tick997b` (run 3679, ticks 15:40, 17:40, 19:40 PST).

Next wake: the list of Run 3659, without mk10b, ref8 and first (handled). postx20 = the blind look and the
three cells' verdicts by the written rule, then `ttp obligation receipt o225` (all 20 judged); post025 = read the
second-seed motion rows in `m025/post/vbsum.txt` (with 2 seeds they carry a verdict): report them, and a row
outside dense's spread reopens that cell (its look again, by the verdict rule); write `judged.post025`. runx20 ended 1 or 6 =
relaunch under a new name, new rc file in `wait997.watchers`, postx20 relaunched on it.

## Run 3682 (11-29, about 13:57-14:10 PST): the second-seed motion rows hold on all 20 cells

Event post025 judged (14:00 PST): post025b ended rc 0 at 13:55 PST, score lines left 0 0 0
- Motion smoothness on 2 seeds, default against dense (`m025/post/vbsum.txt`): 19 of 20 cells within dense's seed
  spread; t2va-mystic-firstlast-10s-8 is outside it upward (0.9795 -> 0.9812, +0.0017 against sd 0.0014, "not
  significant"): the default is the smoother arm, so nothing is worse. Gaps: 4-step ref2va cells -0.0003 to
  +0.0001; 4-step keyframe cells -0.0008 to +0.0008; 8-step ref2va cells -0.0004 to +0.0006; 8-step keyframe cells
  +0.0017 to +0.0043. Every cell reads "4 of 4 dimensions scored: pass". No cell reopens; the 17 verdicts stand.
- No code change. Mark `m025/post/judged.post025` written. Reported: `ttp note`, o225 and o93 progress.
- The extension: runx20's first job is in (x10ia.1 = blx04 job 440, submitted 13:46 PST after 37 refused submits,
  queued at 13:58 PST). Four more units follow (x10ib, x6i, x10ta, x10tb), each a 600 s preemptable job that
  waits its turn. postx20 scores as clips arrive.

Next wake: postx20 = the blind look (subagents read `<sheet>/m025/x20/blind/*.jpg` without the key, then the key
`x20/m025/post/blind-key.json` is applied), the per-pair table and the three cells' verdicts by the rule written
in Run 3659, then `ttp obligation receipt o225` for this task's part (all 20 judged). runx20 ended 1 or 6 =
relaunch under a new name, new rc file in `wait997.watchers`, postx20 relaunched on it.

## Run 3708 (11-29, from 17:44 PST): the extension is rendered and scored; the blind look

Event postx20 (probe 17:44 PST): runx20 rc 0, postx20 rc 0 (17:44:22 PST, score lines left 0 0 0), 60 pairs in the
key, 120 pictures in `<sheet>/m025/x20/blind/`.

How the blind look is run (committed 17:46:22 PST as f08e672acc6, before any mark existed (first marks file
17:47:25 PST) and before this run opened the key; this line first said 17:55 PST, a wrong time, corrected here)
- Two independent readers per pair (subagents; 10 pairs each; reader 1 on the run's model, reader 2 on opus), given
  only the pictures' folder and the pair names. Marks go to `x20/m025/post/blind-marks-r<1|2>-<cell>-<a|b>.json`.
- Reader 1's marks decide by the rule written in Run 3659 (d - e and the kind of flaw). Reader 2 is a check: if
  reader 2's marks alone give a cell a stricter verdict than reader 1's, the stricter verdict stands. Never the
  looser one.
- Seams or grid artifacts marked in the default arm by either reader: this run opens that pair's pictures itself
  before the verdict; confirmed = the cell fails.

SUPERSEDED at 18:05 PST by "Verdicts with both looks" below: all three cells FAIL. What this section says of the
first look's marks, VBench, background, first pass and clip times stands; its verdict line and its last paragraph do not.
Event postx20 judged (17:55 PST): all three cells pass by the rule of Run 3659; 20 of 20 Mystic 0.25 cells are judged
- Blind look, key applied by `tally20.py` (`x20/m025/post/blind-tally.txt`; 12 marks files, 20 pairs a cell and
  reader; no seams or grid marked by either reader in any of the 60 pairs; every mark is "side-by-side only"):
  | cell | reader 1 d / e | reader 2 d / e | pairs where the default is worse |
  |---|---|---|---|
  | mystic-i2v-10s-8 | 2 / 1 | 1 / 0 | s4255 can label smeared (both readers); s4247 hedgehog spines hazy (r1) |
  | mystic-i2v-6s-8 | 1 / 0 | 0 / 0 | s4246 owl face slightly softer, a door text line smeared (r1) |
  | mystic-t2v-10s-8 | 2 / 1 | 0 / 0 | s4245 a second walking stick at frames 194, 235 (r1); s4258 door decal smeared (r1) |
  Dense worse: i2v-10s s4258 (owl wings, r1), t2v-10s s4243 (shirt print, r1). d - e <= 1 for both readers in each cell.
- VBench on 20 pairs, default against dense (`vbsum.txt`): imaging 0.7050 -> 0.7021, 0.7008 -> 0.6978, 0.7143 ->
  0.7138; dense's seed sd 0.072, 0.081, 0.048: within spread. Subject and background gaps -0.0035 to +0.0003: within
  spread. Per seed, imaging is lower with the default on 17, 12 and 11 of 20 pairs (worst -0.011 s4250, -0.021 s4250,
  -0.018 s4244; median -0.003, -0.001, -0.001; best +0.003, +0.007, +0.018). On image 10 s the drop is small (0.4%)
  but on nearly every pair (paired se 0.0007): real, and far inside the seed spread, so the written rule passes it.
- Background rule (`report.txt`): image jobs 24 counted pairs, mean ratio 1.03 against the line 1.94, +0.008 px a
  frame, 0 pairs outside; text jobs 3 counted, 1.01 against 2.53, 0 outside. Not failed.
- First pass: PSNR 26.94, 27.55, 24.12 dB (min 22.47, 22.03, 20.62); fine detail 0.988, 0.990, 1.020 (lowest pair
  0.961, 0.946, 1.002).
- This run's own look after the key (not blind, 2 pictures): `blind/mystic-i2v-10s-8_s4255_detail.jpg`: the can's
  print is smeared in the default at frames 194 and 235, sharp in dense, the fingers sharp in both: a real flaw on
  that pair. `blind/mystic-t2v-10s-8_s4245_frames.jpg`: at frame 235 the default shows a stick leaning by the
  backpack and one in her hand; dense shows only the one in her hand. Both are counted in d above; neither changes
  d - e. The can request (ex2 = seeds 4243, 4249, 4255, 4261): marked blind on 4255 only; the earlier non-blind look
  had 4243 softer, which neither blind reader marked. The stick: the same clip the first look found (4243-4245 are
  the re-run's clips), on no other of the 20.
- Clip times (17 timed clips an arm): 17.14 -> 14.52 s, 10.70 -> 9.77 s, 16.77 -> 13.95 s.
- No code change: the entries are already on ltx-rt (bc83f80b9d3; tip b4e392ce433). Off switch H3_SOL_ATTN=0.
  Mark `m025/post/judged.postx20` written. Reported: `ttp note`, o93 progress, o225 receipt (this task's part),
  one note to sulphur. Every look is by AI on stills and crops; no person has played the clips. The playable pairs:
  `<sheet>/m025/x20/index.html`.

Nothing is left for this task. If the user wants the can flaw to count against image 10 s at 8 steps: lower
`("image", 8)` in `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]` from `get_num_frames(10)` to `get_num_frames(6)`
in its own commit (costs 2.6 s a clip on those jobs; 6 s image jobs keep Sol).

Instrument miss found after the reports of 17:56 PST went out, and how it is repaired (committed 17:58:42 PST 11-29 as 042afa0f434,
before any can picture, key or mark of this second look existed)
- Miss: the blind detail windows are picked by the fine-detail measure and need not cover the object that is flawed.
  For mystic-i2v-10s-8 seed 4243 neither window shows the drink can, where the first look (line "seed 4243, the drink
  can's print is clearly softer, frames 150-237") had the default softer; the readers saw that can only at half size
  and marked nothing. So "image 10 s passes" rests on pictures that hid a known flaw. The pass reported at 17:56 PST
  (ttp note, o93 progress, o225 receipt, sulphur note 782706b92ba08544) is not final until this look is in.
- Second look, blind, can region only: the four seeds of the can request (ex2 = 4243, 4249, 4255, 4261) of the two
  image cells (mystic-i2v-10s-8, mystic-i2v-6s-8): 8 pairs. `can20.py` cuts one full-size window, x 672-1344,
  y 192-768 (672x576), the same for both arms, at 62%, 75%, 87% and 97% of the clip, A beside B in an order drawn
  fresh per pair (seed string "t997 can <pair>"), 2 pictures a pair so nothing is scaled down; the key goes to
  `x20/m025/post/can-key.json`. If the overview (dense arm only, quarter size, the window drawn) shows the can
  outside the window on a pair, that pair's window moves, the same for both arms. The text cell is left out: its
  clips have no shared first image, so no fixed window holds the can, and no miss is known there.
- Readers: two, as before (reader 1 on the run's model, reader 2 on opus), new subagents given only these pictures,
  the first look's prompt with the picture description changed. Marks: `x20/m025/post/can-marks-r<1|2>.json`.
- Counting, per reader: a pair is default-worse (d) if that reader's first mark or their can mark says so; it is
  dense-worse (e) only if a mark says dense is worse and none says the default is. Then the rule of Run 3659, unchanged.
- "By kind" at d - e of 2 or 3, fixed here before the marks: the cell fails if any counted default-worse pair is a
  smeared or blurred label or print, a doubled, missing or extra object, or a deformed face or hand (the rule's own
  examples), whatever the reader's `plain` field says; it passes with the note only if every such pair is texture
  (fur, spines, fabric) that only differs.
- The stricter of the two readers' verdicts stands, as before. A failing image 10 s cell: `("image", 8)` of the 0.25
  fuse goes from `get_num_frames(10)` to `get_num_frames(6)`; if image 6 s fails too the entry comes out.

Second look, image cells: marks in at 18:00 PST (`can-marks-r1.json`, `can-marks-r2.json`, key `can-key.json`; the
overview showed the can inside the fixed window on all 8 pairs, no window moved)
- Reader 1: the default worse on 6 of 8 pairs (10 s: 4243, 4255, 4261; 6 s: 4243, 4255, 4261), dense worse on 0.
  Reader 2: the default worse on 5 of 8 (10 s: 4243, 4249, 4255; 6 s: 4255, 4261), dense worse on 0. Every mark is
  the can's print or label: softer, blurred, washed out or smeared. No seams.
- The verdicts follow below, after the text cell's can pairs.

Second look, text cell (committed 18:01:57 PST as 4fa597e2533, before any picture, key or mark of it existed; this takes back the line
"The text cell is left out" above, in the stricter direction only)
- Why: the image cells' second look shows the first look's pictures missed the can's softer print on most pairs, so
  mystic-t2v-10s-8's first-look pass rests on the same weak pictures for the one flaw the default is now known to make.
- The four ex2 seeds of mystic-t2v-10s-8 (4243, 4249, 4255, 4261). Window per pair: 672x576, placed by this run on
  an overview of both arms at quarter size so that it holds the can in both arms at the four frames, the same window
  for both arms; a pair whose clips show no can, or whose can does not fit one window in both arms, is left out and
  named. Pictures, key (`can-key.json`, added to), readers, prompt, counting, "by kind" and the stricter-reader rule:
  as for the image cells. Marks: `can-marks-t-r<1|2>.json`.
- Windows: the overview (`can-overview-t.jpg`, both arms) shows a can in all four pairs; the window is moved up 96 px
  on 4243 and 4261 (the can's top sat on the window's upper edge), both arms alike; no pair left out.
- Marks in at 18:03 PST. Reader 1: the default worse on 4249 and 4261 (the can's print and the fingers blurred or
  smeared), neither on 4243 and 4255. Reader 2: the default worse on 4249 (mild), neither on the rest. Dense worse: 0.

Verdicts with both looks (18:05 PST; `tally20.py` -> `x20/m025/post/blind-tally2.txt`): all three cells FAIL
- Can look in all: 12 pairs, two readers, 24 marks: the default worse on 14, dense worse on 0, neither on 10.
  | cell | reader 1 d / e | reader 2 d / e | verdict |
  |---|---|---|---|
  | mystic-i2v-10s-8 | 4 / 1 (d - e 3) | 3 / 0 (3) | fail: by kind, the can's label smeared (4243 "plain" for both readers) |
  | mystic-i2v-6s-8 | 4 / 0 (4) | 2 / 0 (2) | fail: d - e >= 4 for reader 1; by kind for reader 2 |
  | mystic-t2v-10s-8 | 4 / 1 (3) | 1 / 0 (1) | fail by reader 1 (second stick, door decal, can print on 2 pairs); reader 2 alone would pass; the stricter stands |
- The first look's pictures missed the can's softer print on 5 of the 6 image pairs reader 1 marked in the second
  look (4255 at 10 s was the one it caught). VBench imaging had the direction (lower with the default on 17 of 20
  image 10 s pairs) but stays inside the seed spread, so the written imaging clause still does not fail.
- What it means: at 8 steps on the 0.25 fuse Sol softens fine print on a moving object (the can), on about 2 of 3
  can pairs, visible at full size beside dense; on 2 pairs a reader calls it visible without dense beside it.
- Limits: AI readers on stills and full-size crops, no playback by a person. The second look is aimed at one object
  of one request (4 of 20 seeds a cell); it was added after the first look's marks, in the stricter direction, with
  procedure and counting committed before its pictures (042afa0f434, 4fa597e2533).
- The other 17 cells of the 0.25 re-run keep their 3-seed verdicts. Seven of them are 8-step cells (r2v 10 s and
  6 s, text 6 s, the four keyframe cells, which are t2va cells): all three 8-step cells that got 20 seeds fail, so those seven passes are
  weak evidence.
- Code: `("image", 8)` comes out of `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]` (both image cells fail) and
  `("text", 8)` goes from `get_num_frames(10)` to `get_num_frames(6)` (text 10 s fails; text 6 s keeps its 3-seed
  verdict), each in its own commit on the task branch, rebased on origin/ltx-rt (b4e392ce433). Sulphur's Mystic workers set
  `H3_SOL_ATTN=1` themselves, so what they serve does not change with it: they are told.

Landing (18:18 PST 11-29): c58ab0a78d0 and 3e6db2f8075 on ltx-rt
- c58ab0a78d0: `("image", 8)` out of `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]`. 3e6db2f8075: `("text", 8)`
  from `get_num_frames(10)` to `get_num_frames(6)`. 11 added lines (policy.py 5, the schedule test 6).
- Checks: host tests 168 passed on the head; the changed test on the base policy fails on 3 rows
  (`[v1tm025-env25-text-8-243-False]`, `[v1tm025-env29-image-8-243-False]`, `[v1tm025-env30-image-8-158-False]`),
  35 pass; `ttp checks --target origin/ltx-rt` 4 passed (tree 83a579225844); `ttp slop` clean.
- The review lane blocked the first head (f54f2233430, 3a0653c932c: same tree): on a t2va pipeline the 0.25 fuse still
  runs text and start-frame jobs at 8 steps with Sol by default up to 10 s (the preset default, since c70e2d5810b
  put the fuse into `_MYSTIC_FUSES`), while the commit messages read as if the cells were removed. Settled by
  rewording both commits to say the t2va default is unchanged and why; lane pass on 3e6db2f8075
  (`state/runs/3708/ponytail.json`). Its open note: the policy.py comment above the 0.25 entry does not say that a
  t2va pipeline still runs these jobs with Sol.
- Why the t2va default was not changed here: the rule written in Run 3659 names only `SOL_DEFAULT_ON_REF`; no clip of
  this task shows 8-step text or start-frame jobs of this fuse on a t2va pipeline; `SOL_DEFAULT_ON_T2VA` can only
  raise a job's limit, so lowering one needs a new mechanism. It is a follow-up.
- NOT CHECKED: the served path. Sulphur's start-frame jobs run on t2va workers with `H3_SOL_ATTN=1`. The 20-seed look
  ran on a ref2va pipeline (same weights and schedule, other token layout). The result is a warning for the served
  path, not a measurement of it.
- Corrections sent for the wrong "all pass" of 17:56 PST: `ttp note` (18:05 PST), o93 and o225 progress lines,
  o225 receipt replaced (18:20 PST; `obligation reopen` is refused inside a run), sulphur note 1a9f6e1437c6f541
  (replaces 782706b92ba08544).
- Hand-off: done, outcome landed. Follow-ups: the can request on a t2va pipeline as sulphur serves it; the other
  8-step cells of the 0.25 fuse and the 0.75 fuse's 8-step entries (start with the blind can look on the seed-4243
  clips already on disk, CPU only).
